"""Tests for the REFLEX PATH · DEADLINE dashboard panel.

The panel is the static twin of ``examples/reflex_deadline_probe.py`` cells
A-E (direction 15), re-derived: ``dashboard/reflex_deadline.py`` runs one real
``Agent`` tick with a 25 ms ``deliberate()``, plays a 5-waypoint chunk over 500
control ticks, steps one ``SafetyEnforcer`` across the joint box, measures one
watchdog interval and reads the two ``EmergencyStop`` classes.

  DEP-072  the loop is work + sleep; a 25 ms JEPA turns 100 Hz into ~25 Hz and
           nothing counted the slip                    (CLOSED, iteration-074)
  DEP-073  the interpolated stream was computed and thrown away; no chunk
           cursor, last waypoint never emitted        (CLOSED, iteration-075)
  DEP-074  SafetyEnforcer had no rate bound and skipped the clamp on dof mismatch
                                                       (CLOSED, iteration-076)
  DEP-075  ReflexWatchdog had 0 callers, measured an interval, and its
           emergency_stop() raised               (CLOSED, iteration-077)
  DEP-076  two EmergencyStop classes — a reflex kill escapes Agent.run
                                                       (CLOSED, iteration-078)
  DEP-080  the watchdog's latched stop is never delivered — a cold first tick
           measures 35.8 ms against the 10 ms budget     (still open)

The panel reports DEP-080 as a flag, not a failure; the contract statements
cover the five fixes and re-open a flag on a regression.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest

_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.reflex_deadline import (
    BUDGET_MS,
    CHUNK_LEN,
    LOOP_TICKS,
    SLOW_JEPA_S,
    analyze,
)
from dashboard.server import (
    _REFLEX_DEADLINE_CACHE,
    _reflex_deadline_live,
    _reflex_deadline_state,
    _reflex_deadline_state_for,
)

_DASHBOARD_HTML = _PROJECT_ROOT / "dashboard" / "index.html"
_PROBE = _PROJECT_ROOT / "examples" / "reflex_deadline_probe.py"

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
if (typeof sandbox.renderReflexDeadline !== "function") {
  throw new Error("renderReflexDeadline is not defined in index.html");
}
sandbox.renderReflexDeadline(payload);
process.stdout.write(JSON.stringify({
  badge: get("rd-badge").textContent,
  budget: get("rd-budget").textContent,
  readers: get("rd-readers").textContent,
  fields: get("rd-fields").textContent,
  run: get("rd-run").textContent,
  idle: get("rd-idle").textContent,
  slow: get("rd-slow").textContent,
  period: get("rd-period").textContent,
  summary: get("rd-summarytxt").textContent,
  maxwork: get("rd-maxwork").textContent,
  cursor: get("rd-cursor").textContent,
  waypoints: get("rd-waypoints").textContent,
  refill: get("rd-refill").textContent,
  rate: get("rd-rate").textContent,
  dof: get("rd-dof").textContent,
  watchdog: get("rd-watchdog").textContent,
  estop: get("rd-estop").textContent,
  live: get("rd-live").textContent,
  contract: get("rd-contract").textContent,
  warning: get("rd-warning").textContent,
  warningDisplay: get("rd-warning").style.display,
  flags: get("rd-flags").innerHTML,
  tbody: get("rd-tbody").innerHTML,
  ctbody: get("rd-contract-tbody").innerHTML,
  note: get("rd-note").textContent,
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
    spec = importlib.util.spec_from_file_location(
        "reflex_deadline_probe_for_viz", _PROBE
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _panel(block: dict) -> dict:
    return {
        "available": True,
        "static": block["static"],
        "measured": block["measured"],
        "live": {"reflex": None},
        "flags": block["flags"],
        "contract": block["contract"],
        "contract_held": block["contract_held"],
        "contract_total": block["contract_total"],
        "open_items": block["open_items"],
    }


# ── static facts vs the probe's own cells ─────────────────────────────


class TestStatic:
    def test_budget_is_the_config_default(self, block):
        s = block["static"]
        assert s["budget_ms"] == BUDGET_MS == 10.0
        assert s["budget_s"] == 0.01
        assert s["tick_hz"] == 100.0
        assert s["tick_period_s"] == pytest.approx(0.01)
        assert s["policy_hz"] == 1.0
        assert s["control_hz"] == 100.0

    def test_report_fields_are_the_five(self, block):
        assert block["static"]["report_fields"] == [
            "budget_s",
            "overrun",
            "period_s",
            "tick",
            "work_s",
        ]
        assert (
            block["static"]["report_fields"]
            == block["static"]["expected_report_fields"]
        )

    def test_exports(self, block):
        assert block["static"]["exports"] == {
            "ReflexDeadlineMonitor": True,
            "ReflexDeadlineReport": True,
            "ChunkCursor": True,
        }
        assert block["static"]["deadline_module_present"] is True
        assert block["static"]["cursor_module_present"] is True

    def test_max_latency_readers_match_probe_cell_D(self, block, probe_module):
        cell = probe_module.watchdog_cell()
        readers = block["static"]["max_latency_readers"]
        assert readers == cell["config_readers"]
        assert "isonome/core/reflex_deadline.py" in readers
        assert "isonome/core/config.py" not in readers
        assert block["static"]["watchdog_callers"] == cell["watchdog_callers"] == [
            "isonome/core/agent.py"
        ]

    def test_run_loop_is_read_only(self, block):
        s = block["static"]
        assert s["run_loop_deadline_tokens"] == []
        assert s["run_sleeps_on_tick_period"] is True
        assert s["run_catches_safety_estop"] is True
        assert s["tick_wraps_work_in_begin_end"] is True
        assert s["agent_has_deadline_attr"] is True
        assert s["agent_has_chunk_cursor_attr"] is True
        assert s["async_act_uses_cursor"] is True
        assert s["async_act_reads_first_command"] is False


# ── measured cells: the exit questions ────────────────────────────────


class TestLoopCell:
    def test_idle_tick_is_not_an_overrun(self, block):
        loop = block["measured"]["loop"]
        assert loop["idle_overrun"] is False
        assert loop["idle_report"]["period_s"] is None
        assert loop["idle_report"]["overrun"] is False
        assert loop["idle_report"]["tick"] == 1
        assert loop["idle_report"]["work_s"] <= loop["budget_s"]
        assert loop["budget_s"] == 0.01
        assert loop["tick_period_s"] == pytest.approx(0.01)
        assert loop["target_hz"] == 100.0

    def test_every_slow_tick_is_flagged(self, block):
        loop = block["measured"]["loop"]
        assert loop["slow_jepa_ms"] == SLOW_JEPA_S * 1000.0
        assert loop["slow_ticks"] == LOOP_TICKS == 5
        assert loop["slow_overrun_flags"] == [True] * LOOP_TICKS
        assert loop["slow_overrun_count"] == LOOP_TICKS
        assert loop["overrun_count"] == LOOP_TICKS
        assert loop["max_work_s"] > loop["budget_s"]
        assert len(loop["work_ms"]) == LOOP_TICKS
        assert all(w > BUDGET_MS for w in loop["work_ms"])
        assert loop["summary"]["ticks"] == LOOP_TICKS + 1
        assert loop["summary"]["overrun_count"] == LOOP_TICKS
        assert loop["summary"]["overrun_fraction"] == pytest.approx(5 / 6)

    def test_period_is_work_plus_sleep(self, block):
        loop = block["measured"]["loop"]
        assert len(loop["periods_ms"]) == LOOP_TICKS - 1
        assert all(p > 10.0 for p in loop["periods_ms"])
        assert loop["period_exceeds_sleep_s"] is True
        assert loop["slip_ms_over_period"] > 0
        assert 10.0 < loop["effective_hz"] < 100.0

    def test_rows_are_the_idle_then_slow_ticks(self, block):
        rows = block["measured"]["loop"]["rows"]
        assert len(rows) == LOOP_TICKS + 1
        assert rows[0]["label"] == "idle"
        assert rows[0]["overrun"] is False
        assert rows[0]["period_ms"] is None
        assert [r["label"] for r in rows[1:]] == ["slow 25 ms"] * LOOP_TICKS
        assert all(r["overrun"] for r in rows[1:])
        assert all(r["budget_ms"] == BUDGET_MS for r in rows)
        assert all(r["period_ms"] is not None for r in rows[2:])


class TestCursorCell:
    def test_one_command_per_tick(self, block):
        c = block["measured"]["cursor"]
        assert c["ticks"] == CHUNK_LEN * 100 == 500
        assert c["act_calls"] == 500
        assert c["commands_executed"] == 500
        assert c["commands_per_tick"] == 1
        assert c["interpolations_for_chunk"] == 1
        assert c["interpolated_stream_len"] == 500
        assert c["cursor_is_shared"] is True

    def test_reaches_the_last_waypoint(self, block):
        c = block["measured"]["cursor"]
        assert c["waypoints_hit"] == c["waypoints_expected"] == CHUNK_LEN
        assert c["reaches_last_waypoint"] is True
        assert c["last"] == c["last_waypoint"] == 0.56
        assert c["first"] == 0.0
        assert c["cursor_remaining_after_chunk"] == 0
        assert c["cursor_refilled_on_next_tick"] is True
        assert c["refilled_first"] == 0.0


class TestRateBoundCell:
    """DEP-074 (iteration-076): the enforcer now bounds the per-tick delta and
    refuses a dof mismatch.  The legacy default is unchanged."""

    def test_legacy_default_is_unchanged(self, block):
        r = block["measured"]["rate_limit"]
        assert r["enforcer_step_delta"] == 2.0
        assert r["enforcer_was_clamped"] == [False, False]
        assert r["enforcer_has_previous_state"] is False
        assert r["enforcer_clamp_reason"] == [None, None]
        assert r["first_command"] == [-1.0, -1.0]
        assert r["second_command"] == [1.0, 1.0]

    def test_bounded_step_clamps_to_the_per_tick_delta(self, block):
        b = block["measured"]["rate_limit"]["bounded"]
        assert b["max_velocity"] == [1.0, 1.0]
        assert b["dt"] == pytest.approx(0.01)
        assert b["max_delta"] == pytest.approx(0.01)
        assert b["first_command"] == [-1.0, -1.0]
        assert b["first_was_clamped"] is False
        assert b["step_command"] == [-0.99, -0.99]
        assert b["step_delta"] == pytest.approx(0.01)
        assert b["step_was_clamped"] is True
        assert b["step_clamp_reason"] == "rate"
        assert b["back_command"] == [-1.0, -1.0]
        assert b["max_step_delta"] == pytest.approx(0.01)
        assert b["keeps_previous_state"] is True

    def test_dof_mismatch_is_refused(self, block):
        r = block["measured"]["rate_limit"]
        assert r["dof_mismatch_refused"] is True
        assert r["dof_mismatch_command"] is None
        assert r["dof_mismatch_error"].startswith("DofMismatchError")
        assert "4 joints" in r["dof_mismatch_error"]
        assert r["limits_dof"] == 2
        assert r["limits_fields"] == ["lower", "max_velocity", "upper"]
        assert r["limits_has_velocity_bound"] is True

    def test_bound_is_per_joint_and_combines_with_the_box(self, block):
        r = block["measured"]["rate_limit"]
        assert r["per_joint"]["step_command"] == [-0.995, -0.98]
        assert r["per_joint"]["reasons"] == "rate"
        assert r["both_bounds"]["command"] == [1.0, 1.0]
        assert r["both_bounds"]["was_clamped"] is True
        assert r["both_bounds"]["clamp_reason"] == "rate+position"
        assert r["no_dt_error"].startswith("ValueError")
        assert "pass dt" in r["no_dt_error"]

    def test_layer_streams(self, block):
        r = block["measured"]["rate_limit"]
        limited = r["layer_rate_limited"]
        assert limited["emitted"] == 200
        assert limited["max_step_delta"] == pytest.approx(0.01)
        assert limited["clamped_count"] == 199
        assert limited["last"] == pytest.approx(0.99, abs=1e-4)
        legacy = r["layer_legacy"]
        assert legacy["emitted"] == 200
        assert legacy["max_step_delta"] == pytest.approx(0.02)
        assert legacy["clamped_count"] == 0
        assert legacy["last"] == pytest.approx(1.0)

    def test_rate_bound_is_closed(self, block):
        r = block["measured"]["rate_limit"]
        assert r["config_has_velocity_bound"] is False
        assert r["velocity_limit_tokens"] == [
            "isonome/core/layers/reflex.py",
            "isonome/core/state.py",
        ]
        assert block["flags"]["dep074"] is False


class TestOpenFollowUps:
    def test_watchdog_is_armed(self, block):
        w = block["measured"]["watchdog"]
        assert w["check_immediately_after_record"] is True
        assert w["check_after_20ms_interval"] is False
        assert w["latency_after_20ms_ms"] > BUDGET_MS
        assert w["healthy"]["tripped"] is False
        assert w["healthy"]["fires"] == 0
        assert w["healthy"]["stop_command"] is None
        assert w["fire_once"] == {"fires": 1, "misses": 1, "tripped": True}
        assert w["second_check"] == {"healthy": False, "fires": 1, "misses": 2}
        assert w["stop_command"] == [0.0, 0.0]
        assert w["emergency_stop_returned"] == "MotorCommand"
        assert w["emergency_stop_idempotent"] is True
        assert block["flags"]["dep075"] is False

    def test_the_tick_arms_the_watchdog(self, block):
        tick = block["measured"]["watchdog"]["agent_tick"]
        first = tick["first_observation"]
        assert tick["budget_from_config_ms"] == BUDGET_MS
        assert tick["dof_from_urdf"] == tick["delivery"]["stop_command_len"] == 7
        assert first["tripped"] is True
        assert first["fires"] == 1
        assert first["misses"] == 1
        assert first["latency_ms"] > BUDGET_MS
        assert block["static"]["agent_has_watchdog_attr"] is True
        assert block["static"]["tick_arms_watchdog"] is True

    def test_one_estop_class(self, block):
        e = block["measured"]["estop"]
        assert e["same_class"] is True
        assert e["reflex_stop_is_safety_stop"] is True
        assert e["reflex_stop_module"] == "isonome.core.safety"
        assert e["safety_stop_module"] == "isonome.core.safety"
        ss = e["safe_stop"]
        assert ss["tick_calls"] == 2
        assert ss["acts_total"] == 2
        assert ss["zero_commands_after_estop"] == 1
        assert ss["mode_after_run"] == "safe_stop"
        assert ss["stop_delivered"] is True
        assert block["flags"]["dep076"] is False

    def test_the_first_miss_is_warmup_and_does_not_deliver(self, block):
        # DEP-080: one slow tick is the delivery policy's warm-up — the stop is
        # latched on the watchdog, the tick still plays its command, RUNTIME.
        first = block["measured"]["watchdog"]["agent_tick"]["first_observation"]
        assert first["policy_observations"] == 1
        assert first["policy_consecutive"] == 0
        assert first["stop_delivered"] is False
        assert first["mode_after_tick"] == "runtime"
        assert first["acts"] == 1

    def test_two_consecutive_misses_deliver_one_zero_command(self, block):
        tick = block["measured"]["watchdog"]["agent_tick"]
        delivery = tick["delivery"]
        assert delivery["observations_until_stop"] == 3
        assert delivery["policy_observations"] == 3
        assert delivery["policy_consecutive"] == 2
        assert delivery["policy_delivered"] is True
        assert delivery["stop_delivered"] is True
        assert delivery["mode_after_tick"] == "safe_stop"
        assert delivery["acts_total"] == 3
        assert delivery["acts_in_delivery_tick"] == 1
        assert delivery["fires"] == 1
        assert delivery["misses"] == 3
        assert delivery["stop_command_len"] == 7
        assert tick["policy_type"] == "DeliveryPolicy"
        assert tick["policy_module"] == "isonome.core.safety"
        assert block["static"]["agent_has_stop_policy_attr"] is True
        assert block["static"]["tick_observes_delivery_policy"] is True
        assert block["static"]["tick_delivers_on_decision"] is True
        assert block["static"]["safety_defines_delivery_policy"] is True

    def test_clear_stop_rearms(self, block):
        rearm = block["measured"]["watchdog"]["agent_tick"]["rearm"]
        assert rearm["cleared"] is True
        assert rearm["mode_after_clear"] == "runtime"
        assert rearm["tick_after_clear_acts"] == 1
        assert rearm["mode_after_rearm_tick"] == "runtime"
        assert rearm["watchdog_tripped"] is False
        assert rearm["stop_delivered_latch"] is False
        assert rearm["policy_delivered"] is False
        assert rearm["policy_observations"] == 1
        assert block["static"]["agent_has_clear_stop"] is True
        assert block["flags"]["dep080"] is False


class TestContractAndFlags:
    def test_resolved_flags_are_clear(self, block):
        assert block["flags"]["dep072"] is False
        assert block["flags"]["dep073"] is False
        assert block["flags"]["dep074"] is False
        assert block["flags"]["dep075"] is False
        assert block["flags"]["dep076"] is False
        assert block["flags"]["dep080"] is False
        assert block["flags"]["report_is_read_only"] is True

    def test_contract_is_fifteen_of_fifteen(self, block):
        contract = block["contract"]
        assert len(contract) == 15
        assert all(contract.values()), contract
        assert block["contract_held"] == block["contract_total"] == 15
        assert "estop_is_one_class" in contract
        assert "estop_stops_the_loop_with_one_zero" in contract
        assert "miss_delivers_a_stop_after_warmup" in contract
        assert "stop_can_be_cleared" in contract

    def test_no_open_follow_ups_remain(self, block):
        assert block["open_items"] == []

    def test_missing_root_is_unavailable(self, tmp_path):
        res = analyze(tmp_path)
        assert res["available"] is False
        assert res["contract"] == {}
        assert res["open_items"] == []


# ── server wiring ─────────────────────────────────────────────────────


class _StubMonitor:
    tick = 4
    overrun_count = 2
    max_work_s = 0.031
    budget_s = 0.01
    last_report = None


class _StubAgent:
    deadline = _StubMonitor()


class TestServerWiring:
    def test_state_is_cached(self, block):
        _REFLEX_DEADLINE_CACHE.clear()
        first = _reflex_deadline_state()
        second = _reflex_deadline_state()
        assert first is second
        assert first["available"] is True
        assert first["contract_held"] == 15

    def test_state_for_without_a_deadline_monitor(self, block):
        payload = _reflex_deadline_state_for(object())
        assert payload["available"] is True
        assert payload["live"] == {"reflex": None}
        assert payload["flags"]["dep072"] is False
        assert payload["flags"]["dep074"] is False
        assert payload["contract_total"] == 15

    def test_state_for_reads_the_live_counters(self, block):
        payload = _reflex_deadline_state_for(_StubAgent())
        assert payload["live"]["reflex"] == {
            "tick": 4,
            "overrun_count": 2,
            "max_work_s": 0.031,
            "budget_s": 0.01,
            "last_report": None,
        }
        assert _reflex_deadline_live(object()) is None

    def test_state_json_serializable(self, block):
        payload = _reflex_deadline_state_for(_StubAgent())
        json.dumps(payload, default=str)

    def test_extract_agent_state_carries_the_key(self):
        import inspect

        from dashboard import server

        src = inspect.getsource(server.extract_agent_state)
        assert "reflex_deadline = _reflex_deadline_state_for(agent)" in src
        assert '"reflex_deadline": reflex_deadline' in src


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
    tmp = tmp_path_factory.mktemp("rd")
    return _render_node({"reflex_deadline": _panel(block)}, tmp)


@pytest.mark.skipif(not _node_available(), reason="node is not installed")
class TestPanelHtml:
    def test_badge_and_contract(self, out):
        assert out["badge"] == "HOLDING"
        assert out["contract"] == "15/15"
        assert out["ctbody"].count("PASS") == 15
        assert "FAIL" not in out["ctbody"]
        assert out["warningDisplay"] == "none"

    def test_summary_text(self, out):
        assert "10 ms = 0.01 s" in out["budget"]
        assert "(100 Hz)" in out["budget"]
        assert "isonome/core/reflex_deadline.py" in out["readers"]
        assert "3" in out["readers"].split(" ")[0]
        assert out["fields"] == "budget_s, overrun, period_s, tick, work_s"
        assert "unchanged" in out["run"]
        assert "0 deadline tokens" in out["run"]
        assert "overrun false" in out["idle"]
        assert "none (first tick" in out["idle"]
        assert out["slow"].startswith("5 ticks at 25 ms")
        assert "overrun 5/5" in out["slow"]
        assert out["slow"].endswith("TTTTT")
        assert "ms" in out["period"]
        assert "vs target 100" in out["period"]
        assert "ticks 6" in out["summary"]
        assert "overrun 5" in out["summary"]
        assert "fraction 0.833" in out["summary"]
        assert "vs budget 10 ms" in out["maxwork"]

    def test_cursor_text(self, out):
        assert "500 ticks" in out["cursor"]
        assert "500 acts" in out["cursor"]
        assert "500 commands" in out["cursor"]
        assert "1/tick" in out["cursor"]
        assert "interpolations for the chunk 1" in out["cursor"]
        assert "5/5 waypoints" in out["waypoints"]
        assert "reaches true" in out["waypoints"]
        assert "remaining 0" in out["refill"]
        assert "next tick re-plans true" in out["refill"]

    def test_live_row_says_no_reflex_loop(self, out):
        assert "IsonomeAgent" in out["live"]
        assert "deadline monitor absent" in out["live"]

    def test_rate_rows(self, out):
        assert "legacy delta 2 " in out["rate"]
        assert "max_velocity 0.01/tick" in out["rate"]
        assert "step -0.99,-0.99" in out["rate"]
        assert "clamped true" in out["rate"]
        assert "reason rate" in out["rate"]
        assert "4-dof vs 2-limit" in out["dof"]
        assert "refused" in out["dof"]
        assert out["dof"].startswith("4-dof vs 2-limit \u2192 refused")
        assert "DofMismatchError" in out["dof"]

    def test_watchdog_row_reads_cell_d(self, out):
        assert out["watchdog"].startswith("armed by tick")
        assert "budget 10 ms" in out["watchdog"]
        assert "warm-up miss" in out["watchdog"]
        assert "tripped true" in out["watchdog"]
        assert "delivered false" in out["watchdog"]
        assert "mode runtime" in out["watchdog"]
        assert "one zero 7\u00d7stop on observation 3" in out["watchdog"]
        assert "mode safe_stop" in out["watchdog"]
        assert "clear_stop \u2192 runtime" in out["watchdog"]
        assert "healthy fires 0" in out["watchdog"]
        assert "emergency_stop() \u2192 MotorCommand" in out["watchdog"]
        assert "1 callers" in out["watchdog"]

    def test_estop_row_reads_cell_e(self, out):
        assert "one class true" in out["estop"]
        assert "module isonome.core.safety" in out["estop"]
        assert "run() catches it true" in out["estop"]
        assert "ticks 2" in out["estop"]
        assert "zero commands after the stop 1" in out["estop"]
        assert "mode after run safe_stop" in out["estop"]

    def test_flags_show_all_six_clear(self, out):
        assert out["flags"].count("credit-flag-clear") == 7
        assert out["flags"].count("credit-flag-active") == 0
        assert "CLEAR \u00b7 DEP-072" in out["flags"]
        assert "CLEAR \u00b7 DEP-073" in out["flags"]
        assert "CLEAR \u00b7 DEP-074" in out["flags"]
        assert "CLEAR \u00b7 DEP-075" in out["flags"]
        assert "CLEAR \u00b7 DEP-076" in out["flags"]
        assert "CLEAR \u00b7 DEP-080" in out["flags"]
        assert "2ND CONSECUTIVE MISS DELIVERS ONE ZERO" in out["flags"]
        assert "0 OPEN FOLLOW-UPS" in out["flags"]

    def test_tick_table_has_six_rows(self, out):
        assert out["tbody"].count("<tr>") == 6
        assert out["tbody"].count("OVERRUN") == 5
        assert out["tbody"].count("in budget") == 1
        assert "idle" in out["tbody"]
        assert "slow 25 ms" in out["tbody"]

    def test_note_names_the_fixes(self, out):
        assert "DEP-072 fixed, iteration-074" in out["note"]
        assert "DEP-073 fixed, iteration-075" in out["note"]
        assert "DEP-074 fixed, iteration-076" in out["note"]
        assert "DofMismatchError" in out["note"]
        assert "DEP-075 fixed, iteration-077" in out["note"]
        assert "DEP-076 fixed, iteration-078" in out["note"]
        assert "DEP-080 fixed, iteration-079" in out["note"]
        assert "DeliveryPolicy" in out["note"]
        assert "warm-up" in out["note"]
        assert "clear_stop" in out["note"]


@pytest.mark.skipif(not _node_available(), reason="node is not installed")
def test_panel_handles_missing_block():
    import tempfile

    tmp = pathlib.Path(tempfile.mkdtemp())
    out = _render_node({"reflex_deadline": {"available": False, "error": "boom"}}, tmp)
    assert out["badge"] == "NO SOURCE"
    assert out["budget"] == "--"
    assert "boom" in out["note"]
