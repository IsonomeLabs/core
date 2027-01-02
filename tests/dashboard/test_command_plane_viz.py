"""Tests for the COMMAND PLANE · WHAT CARRIES A COMMAND BETWEEN COMPONENTS
dashboard panel.

The panel is the static twin of ``examples/transport_probe.py`` cells A–D
(direction 17), re-derived: ``dashboard/command_plane.py`` dumps and reloads
the five command types, boots a real ``Coordinator`` with two sub-agents and a
shared body bridge and counts every ``act()``, runs 20 coordinator ticks and
measures the sub-agent rate, publishes 150 messages on a real ``MessageBus``,
runs ``Coordinator.run()`` for 60 ms and times a loopback pipe round trip.

  DEP-081  Coordinator.boot() leaves sub-agents IDLE; _safe_agent_tick never
           ticks IDLE and re-arms a latched SAFE_STOP                     (open)
  DEP-082  _extract_command reads soma._last_command; with a bridge every
           partial is zeros, 3 acts per tick, last write 0.0             (open)
  DEP-083  no stamp on any command type; model_dump() is one-way         (open)
  DEP-084  MessageBus has 0 production importers, drops 50/150 silently  (open)
  DEP-085  a 200 Hz coordinator drives 100 Hz agents at ~143 Hz          (open)

All five are open; the panel reports them as flags, not failures, and the
contract statements describe the measurement (13/13 today).  A fix flips a flag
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

from dashboard.command_plane import (
    BUS_PUBLISHED,
    CLI_MODULE,
    COMMAND_TYPES,
    CONST_VALUE,
    analyze,
)
from dashboard.server import (
    _COMMAND_PLANE_CACHE,
    _command_plane_live,
    _command_plane_state,
    _command_plane_state_for,
)

_DASHBOARD_HTML = _PROJECT_ROOT / "dashboard" / "index.html"
_PROBE = _PROJECT_ROOT / "examples" / "transport_probe.py"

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
if (typeof sandbox.renderCommandPlane !== "function") {
  throw new Error("renderCommandPlane is not defined in index.html");
}
sandbox.renderCommandPlane(payload);
process.stdout.write(JSON.stringify({
  badge: get("cp-badge").textContent,
  plane: get("cp-plane").textContent,
  crossing: get("cp-crossing").textContent,
  message: get("cp-message").textContent,
  identical: get("cp-identical").textContent,
  write: get("cp-write").textContent,
  boot: get("cp-boot").textContent,
  stoplatch: get("cp-stoplatch").textContent,
  rate: get("cp-rate").textContent,
  bus: get("cp-bus").textContent,
  pipe: get("cp-pipe").textContent,
  runloop: get("cp-runloop").textContent,
  modecheck: get("cp-modecheck").textContent,
  live: get("cp-live").textContent,
  contract: get("cp-contract").textContent,
  warning: get("cp-warning").textContent,
  warningDisplay: get("cp-warning").style.display,
  flags: get("cp-flags").innerHTML,
  tbody: get("cp-tbody").innerHTML,
  ctbody: get("cp-contract-tbody").innerHTML,
  note: get("cp-note").textContent,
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
    spec = importlib.util.spec_from_file_location("transport_probe_for_viz", _PROBE)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _panel(block: dict) -> dict:
    return {
        "available": True,
        "static": block["static"],
        "measured": block["measured"],
        "live": {"command": None},
        "flags": block["flags"],
        "contract": block["contract"],
        "contract_held": block["contract_held"],
        "contract_total": block["contract_total"],
        "open_items": block["open_items"],
    }


# ── static facts ──────────────────────────────────────────────────────


class TestStatic:
    def test_no_transport_object_in_the_package(self, block):
        s = block["static"]
        assert s["source_hits"]["rclpy"] == 0
        assert s["source_hits"]["dds"] == 0
        assert s["ros2_files"] == [CLI_MODULE]
        assert s["message_bus_production_importers"] == []
        assert s["has_rclpy_import"] is False

    def test_command_types_have_no_stamp(self, block):
        s = block["static"]
        assert s["stamped_command_types"] == []
        for name in COMMAND_TYPES:
            assert s["stamped_fields"][name] == []
        assert s["stamped_fields"]["FSMStateSnapshot"] == ["tick_count"]

    def test_the_coordinator_reads_a_private_tensor(self, block):
        s = block["static"]
        assert s["coordinator_reads_private_last_command"] is True
        assert s["agent_writes_private_last_command"] is True

    def test_the_mode_check_promotes_safe_stop_but_not_idle(self, block):
        mode = block["static"]["safe_agent_tick"]
        assert mode["found"] is True
        assert mode["compared_modes"] == ["idle", "runtime"]
        assert mode["promotes_idle"] is False
        assert mode["promotes_safe_stop"] is True

    def test_the_coordinator_never_reads_the_sub_agent_rate(self, block):
        assert block["static"]["coordinator_reads_sub_agent_rate"] is False


# ── measured cell B: the message schema ───────────────────────────────


class TestMessageSchemaCell:
    def test_the_dump_cannot_be_loaded(self, block):
        schema = block["measured"]["message_schema"]
        assert schema["roundtrip_ok"] is False
        assert "dof_slice" in schema["roundtrip_error"]
        assert schema["dump_dof_slice"] == [0, 7, None]
        assert schema["slice_roundtrip_equal"] is True

    def test_two_identical_ticks_are_indistinguishable(self, block):
        schema = block["measured"]["message_schema"]
        assert schema["consecutive_payloads_identical"] is True
        assert schema["identical_payloads_indistinguishable"] is True
        assert schema["sequence_observable"] is False

    def test_payload_size_grows_with_dof(self, block):
        payload = block["measured"]["message_schema"]["payload_bytes"]
        assert payload["dof_7"] < payload["dof_14"] < payload["dof_32"]


# ── measured cell C: the write path ───────────────────────────────────


class TestCommandPlaneCell:
    def test_boot_leaves_agents_idle(self, block):
        plane = block["measured"]["command_plane"]
        assert plane["modes_after_coordinator_boot"] == ["idle", "idle"]
        assert plane["as_booted_acts"] == 1
        assert plane["as_booted_act_labels"] == ["coord"]
        assert plane["sub_agents_that_executed_as_booted"] == 0
        assert plane["as_booted_full_action_norm"] == 0.0

    def test_a_bridge_zeros_every_partial(self, block):
        plane = block["measured"]["command_plane"]
        assert plane["soma_last_command_after_tick"] is None
        assert plane["extracted_partial_is_zeros"] is True
        assert plane["no_bridge_soma_last_command"] == CONST_VALUE
        assert plane["no_bridge_full_action_norm"] == CONST_VALUE
        assert plane["sub_agent_command_norm"] == CONST_VALUE
        assert plane["coordinator_full_action_norm"] == 0.0

    def test_three_acts_per_tick_two_writers_last_zero(self, block):
        plane = block["measured"]["command_plane"]
        assert plane["act_calls_per_coordinator_tick"] == 3
        assert plane["writers_on_the_shared_bridge"] == 2
        assert plane["forced_act_labels"] == ["a", "b", "coord"]
        assert plane["forced_act_norms"] == {"a": 0.5, "b": 0.5, "coord": 0.0}
        assert plane["last_write_norm"] == 0.0
        assert plane["last_write_is_zero"] is True

    def test_a_latched_stop_does_not_survive_a_tick(self, block):
        plane = block["measured"]["command_plane"]
        assert plane["stop_latch"]["mode_before_coordinator_tick"] == "safe_stop"
        assert plane["stop_latch_survives_coordinator_tick"] is False
        assert plane["stop_mode_after_coordinator_tick"] == "runtime"


# ── measured cell D: rate and queue ───────────────────────────────────


class TestRateAndQueueCell:
    def test_the_coordinator_outruns_the_declared_rate(self, block):
        rate = block["measured"]["rate_and_queue"]
        assert rate["coordinator_default_hz"] == 200.0
        assert rate["agent_tick_hz"] == 100.0
        assert rate["consumer_outruns_producer"] is True
        assert rate["sub_agent_ticks_under_coordinator"] == 20
        assert rate["sub_agent_rate_vs_declared"] >= 1.15

    def test_the_bus_drops_without_a_counter(self, block):
        rate = block["measured"]["rate_and_queue"]
        assert rate["bus_messages_published"] == BUS_PUBLISHED == 150
        assert rate["bus_queue_maxsize"] == 100
        assert rate["bus_queue_depth_after_publish"] == 100
        assert rate["bus_dropped"] == 50
        assert rate["bus_delivered_callbacks"] == 100
        assert rate["bus_has_drop_counter"] is False
        assert rate["bus_qos_attrs"] == []
        assert rate["bus_tasks_spawned_by_publish"] > 0

    def test_the_crossing_is_cheap(self, block):
        rate = block["measured"]["rate_and_queue"]
        assert rate["pipe_roundtrip_us"] < 100.0
        assert rate["pipe_cost_fraction_of_5ms_budget"] < 0.01

    def test_the_fleet_loop_ticks_nobody(self, block):
        run_loop = block["measured"]["rate_and_queue"]["run_loop"]
        assert run_loop["acts"] > 0
        assert run_loop["sub_agent_acts"] == 0
        assert run_loop["zero_acts"] == run_loop["acts"]


# ── the panel agrees with the probe's own cells ───────────────────────


class TestAgreesWithProbe:
    def test_cell_b_discrete_fields_agree(self, block, probe_module):
        probe = probe_module.message_schema_cell()
        schema = block["measured"]["message_schema"]
        for key in (
            "partial_fields",
            "full_fields",
            "stamp_fields",
            "types_with_a_stamp",
            "dump_dof_slice",
            "roundtrip_ok",
            "consecutive_payloads_identical",
            "sequence_observable",
        ):
            assert schema[key] == probe[key], key

    def test_cell_c_discrete_fields_agree(self, block, probe_module):
        probe = probe_module.command_plane_cell()
        plane = block["measured"]["command_plane"]
        for key in (
            "modes_after_coordinator_boot",
            "as_booted_acts",
            "as_booted_act_labels",
            "sub_agents_that_executed_as_booted",
            "forced_acts",
            "forced_act_labels",
            "forced_act_norms",
            "act_calls_per_coordinator_tick",
            "writers_on_the_shared_bridge",
            "last_write_norm",
            "last_write_is_zero",
            "soma_last_command_after_tick",
            "extracted_partial_is_zeros",
            "stop_latch_survives_coordinator_tick",
            "stop_mode_after_coordinator_tick",
            "no_bridge_soma_last_command",
            "no_bridge_full_action_norm",
            "no_bridge_merged_from",
        ):
            assert plane[key] == probe[key], key

    def test_cell_d_discrete_fields_agree(self, block, probe_module):
        probe = probe_module.rate_and_queue_cell()
        rate = block["measured"]["rate_and_queue"]
        for key in (
            "coordinator_default_hz",
            "coordinator_tick_period_ms",
            "agent_tick_period_ms",
            "agent_tick_hz",
            "sub_agent_ticks_under_coordinator",
            "consumer_outruns_producer",
            "messages_per_tick",
            "messages_per_second_at_agent_rate",
            "architecture_vla_publish_hz",
            "per_agent_200hz_possible",
            "bus_messages_published",
            "bus_queue_maxsize",
            "bus_queue_depth_after_publish",
            "bus_dropped",
            "bus_delivered_callbacks",
            "bus_has_drop_counter",
            "bus_qos_attrs",
        ):
            assert rate[key] == probe[key], key


# ── contract, flags, open items ───────────────────────────────────────


class TestContractAndFlags:
    def test_contract_is_thirteen_of_thirteen(self, block):
        assert block["contract_total"] == 13
        assert block["contract_held"] == 13
        assert all(block["contract"].values())

    def test_all_five_defects_are_open_flags(self, block):
        flags = block["flags"]
        assert flags["dep081"] is True
        assert flags["dep082"] is True
        assert flags["dep083"] is True
        assert flags["dep084"] is True
        assert flags["dep085"] is True
        assert flags["rclpy_present"] is False
        assert flags["one_writer"] is False
        assert flags["schema_roundtrips"] is False
        assert flags["bus_has_drop_counter"] is False
        assert flags["fleet_loop_ticks_agents"] is False

    def test_open_items_are_the_five_blockers(self, block):
        assert block["open_items"] == ["DEP-081", "DEP-082", "DEP-083", "DEP-084", "DEP-085"]

    def test_missing_root_is_unavailable(self, tmp_path):
        res = analyze(tmp_path)
        assert res["available"] is False
        assert "coordinator.py" in res["error"]
        assert res["contract_total"] == 0
        assert res["open_items"] == ["DEP-081", "DEP-082", "DEP-083", "DEP-084", "DEP-085"]


# ── server wiring ─────────────────────────────────────────────────────


class _StubBridge:
    connected = True


class _StubSoma:
    def __init__(self, last) -> None:
        self._last_command = last


class _StubAgent:
    def __init__(self, last=None) -> None:
        self.soma = _StubSoma(last)
        self._body_bridge = _StubBridge()
        self.mode = type("Mode", (), {"value": "runtime"})()


class TestServerWiring:
    def test_state_is_cached(self, block):
        _COMMAND_PLANE_CACHE.clear()
        first = _command_plane_state()
        second = _command_plane_state()
        assert first is second
        assert first["available"] is True
        assert first["contract_held"] == 13

    def test_state_for_without_a_soma_layer(self, block):
        payload = _command_plane_state_for(object())
        assert payload["available"] is True
        assert payload["live"] == {"command": None}
        assert payload["contract_total"] == 13
        assert payload["open_items"] == ["DEP-081", "DEP-082", "DEP-083", "DEP-084", "DEP-085"]
        assert _command_plane_live(object()) is None

    def test_state_for_reads_the_live_soma_slot(self, block):
        import torch

        payload = _command_plane_state_for(_StubAgent(torch.full((7,), 0.25)))
        assert payload["live"]["command"] == {
            "soma_last_command": 0.25,
            "bridge_connected": True,
            "mode": "runtime",
        }

    def test_state_json_serializable(self, block):
        payload = _command_plane_state_for(_StubAgent())
        json.dumps(payload, default=str)

    def test_extract_agent_state_carries_the_key(self):
        from dashboard import server

        src = inspect.getsource(server.extract_agent_state)
        assert "command_plane = _command_plane_state_for(agent)" in src
        assert '"command_plane": command_plane' in src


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
    tmp = tmp_path_factory.mktemp("cp")
    return _render_node({"command_plane": _panel(block)}, tmp)


@pytest.mark.skipif(not _node_available(), reason="node is not installed")
class TestPanelHtml:
    def test_badge_and_contract(self, out):
        assert out["badge"] == "OPEN \u00b7 5 DEFECTS"
        assert out["contract"] == "13/13"
        assert out["ctbody"].count("PASS") == 13
        assert "FAIL" not in out["ctbody"]
        assert out["warningDisplay"] == "none"

    def test_plane_and_crossing_rows(self, out):
        assert "rclpy 0" in out["plane"]
        assert "DDS 0" in out["plane"]
        assert "ros2 3 in isonome/cli.py" in out["plane"]
        assert "MessageBus importers 0" in out["plane"]
        assert "reads soma._last_command" in out["crossing"]
        assert "with bridge: null" in out["crossing"]
        assert "without bridge: 0.5" in out["crossing"]

    def test_message_and_identical_rows(self, out):
        assert "stamped command types 0" in out["message"]
        assert "stamped: FSMStateSnapshot" in out["message"]
        assert "roundtrip false" in out["message"]
        assert "dof_slice" in out["message"]
        assert "identical payloads true" in out["identical"]
        assert "sequence observable false" in out["identical"]

    def test_write_boot_and_stop_latch_rows(self, out):
        assert "3 acts/tick" in out["write"]
        assert "2 writers" in out["write"]
        assert "a\u2192b\u2192coord" in out["write"]
        assert "last write 0" in out["write"]
        assert "modes after boot [idle, idle]" in out["boot"]
        assert "acts as booted 1" in out["boot"]
        assert "sub-agents executed 0" in out["boot"]
        assert "survives a tick false" in out["stoplatch"]
        assert "mode after tick runtime" in out["stoplatch"]

    def test_rate_bus_pipe_and_runloop_rows(self, out):
        assert "coordinator 200 Hz vs agent 100 Hz" in out["rate"]
        assert "\u00d7 declared" in out["rate"]
        assert "150 published" in out["bus"]
        assert "depth 100/100" in out["bus"]
        assert "dropped 50" in out["bus"]
        assert "drop counter false" in out["bus"]
        assert "QoS attrs 0" in out["bus"]
        assert "round trip" in out["pipe"]
        assert "of the 5 ms budget" in out["pipe"]
        assert "sub-agent acts 0" in out["runloop"]
        assert "zero acts" in out["runloop"]

    def test_modecheck_and_live_rows(self, out):
        assert "compares against [idle, runtime]" in out["modecheck"]
        assert "promotes idle false" in out["modecheck"]
        assert "promotes safe_stop true" in out["modecheck"]
        assert "IsonomeAgent" in out["live"]
        assert "no soma layer" in out["live"]

    def test_flags_show_five_open_defects(self, out):
        assert out["flags"].count("credit-flag-active") == 6
        assert out["flags"].count("credit-flag-clear") == 0
        for dep in ("DEP-081", "DEP-082", "DEP-083", "DEP-084", "DEP-085"):
            assert "OPEN \u00b7 " + dep in out["flags"]
        assert "5 OPEN FOLLOW-UPS" in out["flags"]
        assert "DEP-081 \u00b7 DEP-082 \u00b7 DEP-083 \u00b7 DEP-084 \u00b7 DEP-085" in out["flags"]

    def test_cell_table_has_three_rows(self, out):
        assert out["tbody"].count("<tr>") == 3
        assert out["tbody"].count("credit-bad") == 3
        assert "B \u00b7 message schema" in out["tbody"]
        assert "C \u00b7 write path" in out["tbody"]
        assert "D \u00b7 rate and queue" in out["tbody"]
        assert "OPEN \u00b7 DEP-083" in out["tbody"]
        assert "OPEN \u00b7 DEP-081/082" in out["tbody"]
        assert "OPEN \u00b7 DEP-084/085" in out["tbody"]

    def test_note_names_the_cells_and_the_follow_ups(self, out):
        assert "cells A\u2013D" in out["note"]
        assert "soma._last_command" in out["note"]
        assert "dof_slice" in out["note"]
        assert "SAFE_STOP is promoted" in out["note"]
        assert "DEP-081 \u00b7 DEP-082 \u00b7 DEP-083 \u00b7 DEP-084 \u00b7 DEP-085" in out["note"]

    def test_panel_markup_and_render_call_are_in_the_page(self):
        html = _DASHBOARD_HTML.read_text()
        assert 'id="cp-panel"' in html
        assert 'id="cp-contract-tbody"' in html
        assert "renderCommandPlane(state);" in html
        assert "function renderCommandPlane(state)" in html


@pytest.mark.skipif(not _node_available(), reason="node is not installed")
def test_panel_handles_missing_block():
    import tempfile

    tmp = pathlib.Path(tempfile.mkdtemp())
    out = _render_node({"command_plane": {"available": False, "error": "boom"}}, tmp)
    assert out["badge"] == "NO SOURCE"
    assert out["plane"] == "--"
    assert "boom" in out["note"]
