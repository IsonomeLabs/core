"""Tests for the POLICY CONTEXT · OBSERVATION BUFFER, INFERENCE CONTEXT, WORLD
STATE dashboard panel.

The panel is the static twin of ``examples/vla_context_probe.py`` cells A–C
(direction 16), re-derived: ``dashboard/policy_context.py`` boots a real
``Agent``, swaps in a perceive() that reuses one frame tensor and runs 14
ticks; counts ``load_vla`` calls across two agents, swaps in a synchronous
25 ms policy and measures one tick, a heartbeat gap and two agents on one
loop; and wraps the three readers of one observation before timing 20 ticks
of the ``run()`` schedule.

  DEP-077  no policy history — the only retention is a depth-10
           DiscrepancyBuffer that aliases one live frame; raw_state is
           written and never read                          (open)
  DEP-078  no inference context — one _policy slot per agent, 2 agents = 2
           load_vla calls, and deliberate() blocks the event loop   (open)
  DEP-079  no world state — no world/ring object and a 100 Hz publish
           ceiling from the loop's tick period              (open)

All three are open; the panel reports them as flags, not failures, and the
contract statements describe the measurement (9/9 today).  A fix flips a flag
and fails the statement that names the defect.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import pathlib
import subprocess
import sys

import pytest

_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.policy_context import (
    BUFFER_MAX,
    JEPA_MODULE,
    LOOP_TICKS,
    SLOW_POLICY_MS,
    TICKS,
    analyze,
)
from dashboard.server import (
    _POLICY_CONTEXT_CACHE,
    _policy_context_live,
    _policy_context_state,
    _policy_context_state_for,
)

_DASHBOARD_HTML = _PROJECT_ROOT / "dashboard" / "index.html"
_PROBE = _PROJECT_ROOT / "examples" / "vla_context_probe.py"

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
if (typeof sandbox.renderPolicyContext !== "function") {
  throw new Error("renderPolicyContext is not defined in index.html");
}
sandbox.renderPolicyContext(payload);
process.stdout.write(JSON.stringify({
  badge: get("pc-badge").textContent,
  history: get("pc-history").textContent,
  buffer: get("pc-buffer").textContent,
  slot: get("pc-slot").textContent,
  loads: get("pc-loads").textContent,
  loop: get("pc-loop").textContent,
  serial: get("pc-serial").textContent,
  world: get("pc-world").textContent,
  readers: get("pc-readers").textContent,
  ceiling: get("pc-ceiling").textContent,
  rawstate: get("pc-rawstate").textContent,
  live: get("pc-live").textContent,
  contract: get("pc-contract").textContent,
  warning: get("pc-warning").textContent,
  warningDisplay: get("pc-warning").style.display,
  flags: get("pc-flags").innerHTML,
  tbody: get("pc-tbody").innerHTML,
  ctbody: get("pc-contract-tbody").innerHTML,
  note: get("pc-note").textContent,
}));
"""


def _node_available() -> bool:
    import shutil

    return shutil.which("node") is not None


@pytest.fixture(scope="module")
def block() -> dict:
    return analyze(_PROJECT_ROOT)


@pytest.fixture(scope="module")
def probe_module():
    spec = importlib.util.spec_from_file_location("vla_context_probe_for_viz", _PROBE)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _panel(block: dict) -> dict:
    return {
        "available": True,
        "static": block["static"],
        "measured": block["measured"],
        "live": {"policy": None},
        "flags": block["flags"],
        "contract": block["contract"],
        "contract_held": block["contract_held"],
        "contract_total": block["contract_total"],
        "open_items": block["open_items"],
    }


# ── static facts ──────────────────────────────────────────────────────


class TestStatic:
    def test_buffer_class_and_default_depth(self, block):
        s = block["static"]
        assert s["buffer_class_name"] == "DiscrepancyBuffer"
        assert s["buffer_default_max_size"] == BUFFER_MAX == 10
        assert s["buffer_owners"] == ["isonome/core/layers/cortex.py"]
        assert s["buffer_is_list_source"] is True
        assert s["eviction_is_pop0_source"] is True

    def test_one_policy_slot_and_no_context_object(self, block):
        s = block["static"]
        assert s["jepa_has_policy_slot"] is True
        assert s["jepa_context_attrs"] == []
        assert s["config_context_fields"] == []

    def test_load_vla_has_one_call_site_and_no_thread(self, block):
        s = block["static"]
        assert s["policy_load_call_sites"] == [JEPA_MODULE]
        assert s["deliberate_uses_thread"] is False

    def test_raw_state_is_a_field_with_no_reader(self, block):
        s = block["static"]
        assert s["discrepancy_raw_state_field"] is True
        assert "raw_state" in s["discrepancy_fields"]
        assert s["raw_state_attribute_readers"] == []

    def test_no_world_object_in_source(self, block):
        hits = block["static"]["source_hits"]
        for name in ("world_state", "shared_world", "ring_buffer", "observation_buffer"):
            assert hits[name] == []
        assert hits["inference_context"] == []
        assert hits["contexts"] == []


# ── measured cell A: the observation buffer ───────────────────────────


class TestObservationBufferCell:
    def test_fourteen_ticks_fill_a_depth_ten_buffer(self, block):
        obs = block["measured"]["observation_buffer"]
        assert obs["ticks_run"] == TICKS == 14
        assert obs["retained_entries"] == BUFFER_MAX == 10
        assert obs["buffer_class"] == "DiscrepancyBuffer"
        assert obs["buffer_max_size"] == 10
        assert obs["buffer_is_list"] is True
        assert obs["eviction_is_pop0_hit"] is True
        assert obs["buffer_owners"] == ["isonome/core/layers/cortex.py"]

    def test_a_reused_frame_collapses_the_history(self, block):
        obs = block["measured"]["observation_buffer"]
        assert obs["retained_distinct_frame_sums"] == 1
        assert obs["history_collapsed_to_live_frame"] is True
        assert obs["retained_frame_sums"] == [obs["live_frame_sum"]] * BUFFER_MAX

    def test_the_policy_sees_fresh_objects_the_buffer_sees_one_frame(self, block):
        obs = block["measured"]["observation_buffer"]
        assert obs["raw_states_seen_by_policy"] == TICKS
        assert obs["distinct_raw_states_seen_by_policy"] == TICKS
        assert obs["last_entry_is_policy_input"] is True
        assert obs["jepa_history_attrs"] == []

    def test_raw_state_is_carried_but_unread(self, block):
        obs = block["measured"]["observation_buffer"]
        assert obs["entries_with_raw_state"] == obs["retained_entries"] == 10


# ── measured cell B: inference context ────────────────────────────────


class TestInferenceContextCell:
    def test_one_slot_and_no_context_attrs(self, block):
        inf = block["measured"]["inference_context"]
        assert inf["policy_slots_per_agent"] == 1
        assert inf["context_attrs_on_jepa"] == []
        assert inf["context_fields_in_config"] == []
        assert inf["slow_policy_ms"] == SLOW_POLICY_MS == 25.0

    def test_two_agents_are_two_loads(self, block):
        inf = block["measured"]["inference_context"]
        assert inf["load_vla_calls_for_two_agents"] == 2
        assert inf["shared_policy_between_agents"] is False

    def test_a_sync_policy_blocks_the_loop(self, block):
        inf = block["measured"]["inference_context"]
        assert inf["policy_is_sync_on_loop"] is True
        assert inf["one_tick_ms"] >= SLOW_POLICY_MS
        assert inf["heartbeat_max_gap_ms"] >= SLOW_POLICY_MS * 0.5
        assert inf["loop_blocked_by_policy"] is True

    def test_two_agents_on_one_loop_serialize(self, block):
        inf = block["measured"]["inference_context"]
        assert inf["two_agents_same_loop_ms"] >= SLOW_POLICY_MS * 1.5
        assert inf["two_agents_serialized"] is True


# ── measured cell C: shared world state ───────────────────────────────


class TestWorldStateCell:
    def test_one_observation_three_readers_by_identity(self, block):
        world = block["measured"]["world_state"]
        assert world["producers_per_tick"] == 1
        assert world["readers_per_tick"] == {
            "build_prompt": 1,
            "deliberate": 1,
            "buffer_add": 1,
        }
        assert world["one_object_three_readers"] is True

    def test_no_world_object_exists(self, block):
        world = block["measured"]["world_state"]
        assert world["world_attrs_on_agent"] == []
        assert world["layer_world_attrs"] == []
        for hits in world["source_hits"].values():
            assert hits == []

    def test_the_publish_ceiling_is_the_tick_period(self, block):
        world = block["measured"]["world_state"]
        assert world["tick_period_s"] == 0.01
        assert world["max_publish_hz"] == 100.0
        assert world["can_publish_at_200_hz"] is False
        assert world["loop_ticks"] == LOOP_TICKS == 20
        assert world["loop_effective_hz"] < 100.0


# ── the panel agrees with the probe's own cells ───────────────────────


class TestAgreesWithProbe:
    def test_cell_a_names_agree(self, block, probe_module):
        probe = probe_module.observation_buffer_cell()
        obs = block["measured"]["observation_buffer"]
        for key in (
            "buffer_class",
            "buffer_max_size",
            "ticks_run",
            "retained_entries",
            "retained_distinct_frame_sums",
            "history_collapsed_to_live_frame",
            "jepa_history_attrs",
            "buffer_is_list",
            "eviction_is_pop0_hit",
            "buffer_owners",
        ):
            assert obs[key] == probe[key], key

    def test_cell_b_discrete_fields_agree(self, block, probe_module):
        probe = probe_module.inference_context_cell()
        inf = block["measured"]["inference_context"]
        for key in (
            "policy_slots_per_agent",
            "context_attrs_on_jepa",
            "context_fields_in_config",
            "load_vla_calls_for_two_agents",
            "shared_policy_between_agents",
            "slow_policy_ms",
            "loop_blocked_by_policy",
            "two_agents_serialized",
        ):
            assert inf[key] == probe[key], key

    def test_cell_c_discrete_fields_agree(self, block, probe_module):
        probe = probe_module.world_state_cell()
        world = block["measured"]["world_state"]
        for key in (
            "producers_per_tick",
            "readers_per_tick",
            "one_object_three_readers",
            "world_attrs_on_agent",
            "layer_world_attrs",
            "tick_period_s",
            "max_publish_hz",
            "loop_ticks",
            "can_publish_at_200_hz",
        ):
            assert world[key] == probe[key], key


# ── contract, flags, open items ───────────────────────────────────────


class TestContractAndFlags:
    def test_contract_is_nine_of_nine(self, block):
        assert block["contract_total"] == 9
        assert block["contract_held"] == 9
        assert all(block["contract"].values())

    def test_all_three_defects_are_open_flags(self, block):
        flags = block["flags"]
        assert flags["dep077"] is True
        assert flags["dep078"] is True
        assert flags["dep079"] is True
        assert flags["history_collapsed"] is True
        assert flags["policy_shared_between_agents"] is False
        assert flags["can_publish_at_200_hz"] is False
        assert flags["raw_state_is_write_only"] is True

    def test_open_items_are_the_three_blockers(self, block):
        assert block["open_items"] == ["DEP-077", "DEP-078", "DEP-079"]

    def test_missing_root_is_unavailable(self, tmp_path):
        res = analyze(tmp_path)
        assert res["available"] is False
        assert "jepa.py" in res["error"]
        assert res["contract_total"] == 0
        assert res["open_items"] == ["DEP-077", "DEP-078", "DEP-079"]


# ── server wiring ─────────────────────────────────────────────────────


class _StubJepa:
    def __init__(self) -> None:
        self._policy = object()


class _StubBuffer:
    _max_size = 10

    def __init__(self, n: int = 3) -> None:
        self.buffer = [object() for _ in range(n)]


class _StubCortex:
    def __init__(self, n: int = 3) -> None:
        self.buffer = _StubBuffer(n)


class _StubAgent:
    def __init__(self) -> None:
        self.jepa = _StubJepa()
        self.cortex = _StubCortex(3)


class TestServerWiring:
    def test_state_is_cached(self, block):
        _POLICY_CONTEXT_CACHE.clear()
        first = _policy_context_state()
        second = _policy_context_state()
        assert first is second
        assert first["available"] is True
        assert first["contract_held"] == 9

    def test_state_for_without_a_jepa_layer(self, block):
        payload = _policy_context_state_for(object())
        assert payload["available"] is True
        assert payload["live"] == {"policy": None}
        assert payload["contract_total"] == 9
        assert payload["open_items"] == ["DEP-077", "DEP-078", "DEP-079"]
        assert _policy_context_live(object()) is None

    def test_state_for_reads_the_live_slot(self, block):
        payload = _policy_context_state_for(_StubAgent())
        assert payload["live"]["policy"] == {
            "policy_slots": 1,
            "policy_loaded": True,
            "context_attrs": [],
            "buffer_entries": 3,
            "buffer_max_size": 10,
        }

    def test_state_json_serializable(self, block):
        payload = _policy_context_state_for(_StubAgent())
        json.dumps(payload, default=str)

    def test_extract_agent_state_carries_the_key(self):
        from dashboard import server

        src = inspect.getsource(server.extract_agent_state)
        assert "policy_context = _policy_context_state_for(agent)" in src
        assert '"policy_context": policy_context' in src


# ── the rendered panel (node) ─────────────────────────────────────────


def _render_node(state: dict, tmp: pathlib.Path) -> dict:
    payload = tmp / "payload.json"
    payload.write_text(json.dumps(state, default=str))
    script = tmp / "harness.js"
    script.write_text(_NODE_HARNESS)
    proc = subprocess.run(
        ["node", str(script), str(_DASHBOARD_HTML), str(payload)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


@pytest.fixture(scope="module")
def out(block, tmp_path_factory) -> dict:
    tmp = tmp_path_factory.mktemp("pc")
    return _render_node({"policy_context": _panel(block)}, tmp)


@pytest.mark.skipif(not _node_available(), reason="node is not installed")
class TestPanelHtml:
    def test_badge_and_contract(self, out):
        assert out["badge"] == "OPEN \u00b7 3 DEFECTS"
        assert out["contract"] == "9/9"
        assert out["ctbody"].count("PASS") == 9
        assert "FAIL" not in out["ctbody"]
        assert out["warningDisplay"] == "none"

    def test_history_and_buffer_rows(self, out):
        assert "0 history attrs on JEPALayer" in out["history"]
        assert "CortexLayer.buffer" in out["history"]
        assert "DiscrepancyBuffer(10)" in out["buffer"]
        assert "retained 10" in out["buffer"]
        assert "distinct frame sums 1" in out["buffer"]
        assert "collapsed true" in out["buffer"]
        assert "list true" in out["buffer"]
        assert "pop(0) true" in out["buffer"]

    def test_slot_and_load_rows(self, out):
        assert out["slot"].startswith("1 slot/agent")
        assert "context attrs on jepa 0" in out["slot"]
        assert "config fields 0" in out["slot"]
        assert "load_vla sites isonome/core/layers/jepa.py" in out["slot"]
        assert out["loads"] == "2 agents \u2192 2 load_vla calls \u00b7 shared policy false"

    def test_loop_and_serial_rows(self, out):
        assert "25 ms policy (sync on the loop)" in out["loop"]
        assert "heartbeat gap" in out["loop"]
        assert "blocked true" in out["loop"]
        assert out["serial"].startswith("2 agents on one loop ")
        assert "serialized true" in out["serial"]

    def test_world_readers_and_ceiling_rows(self, out):
        assert "attrs on agent 0" in out["world"]
        assert "on layers 0" in out["world"]
        assert "source hits 0 of 4" in out["world"]
        assert "build_prompt 1" in out["readers"]
        assert "deliberate 1" in out["readers"]
        assert "buffer_add 1" in out["readers"]
        assert "one object three readers true" in out["readers"]
        assert "producers/tick 1" in out["readers"]
        assert "tick period 0.01 s" in out["ceiling"]
        assert "max publish 100 Hz" in out["ceiling"]
        assert "200 Hz reachable false" in out["ceiling"]

    def test_raw_state_row(self, out):
        assert "Discrepancy.raw_state field true" in out["rawstate"]
        assert ".raw_state readers 0 files" in out["rawstate"]
        assert "entries carrying raw_state 10/10" in out["rawstate"]

    def test_live_row_says_no_jepa_layer(self, out):
        assert "IsonomeAgent" in out["live"]
        assert "no JEPA layer" in out["live"]
        assert "policy slot and observation buffer absent" in out["live"]

    def test_flags_show_three_open_defects(self, out):
        assert out["flags"].count("credit-flag-active") == 4
        assert out["flags"].count("credit-flag-clear") == 0
        assert "OPEN \u00b7 DEP-077" in out["flags"]
        assert "OPEN \u00b7 DEP-078" in out["flags"]
        assert "OPEN \u00b7 DEP-079" in out["flags"]
        assert "3 OPEN FOLLOW-UPS" in out["flags"]
        assert "DEP-077 \u00b7 DEP-078 \u00b7 DEP-079" in out["flags"]

    def test_cell_table_has_three_rows(self, out):
        assert out["tbody"].count("<tr>") == 3
        assert out["tbody"].count("credit-bad") == 3
        assert "A \u00b7 observation buffer" in out["tbody"]
        assert "B \u00b7 inference context" in out["tbody"]
        assert "C \u00b7 world state" in out["tbody"]
        assert "OPEN \u00b7 DEP-077" in out["tbody"]
        assert "OPEN \u00b7 DEP-078" in out["tbody"]
        assert "OPEN \u00b7 DEP-079" in out["tbody"]

    def test_note_names_the_three_cells_and_the_follow_ups(self, out):
        assert "cells A\u2013C" in out["note"]
        assert "DiscrepancyBuffer" in out["note"]
        assert "aliasing the newest frame" in out["note"]
        assert "never read" in out["note"]
        assert "serialize" in out["note"]
        assert "200 Hz is not reachable" in out["note"]
        assert "DEP-077 \u00b7 DEP-078 \u00b7 DEP-079" in out["note"]

    def test_panel_markup_and_render_call_are_in_the_page(self):
        html = _DASHBOARD_HTML.read_text()
        assert 'id="pc-panel"' in html
        assert 'id="pc-contract-tbody"' in html
        assert "renderPolicyContext(state);" in html
        assert "function renderPolicyContext(state)" in html


@pytest.mark.skipif(not _node_available(), reason="node is not installed")
def test_panel_handles_missing_block():
    import tempfile

    tmp = pathlib.Path(tempfile.mkdtemp())
    out = _render_node({"policy_context": {"available": False, "error": "boom"}}, tmp)
    assert out["badge"] == "NO SOURCE"
    assert out["history"] == "--"
    assert "boom" in out["note"]
