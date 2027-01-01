"""Tests for the CREDIT LEDGER · REPORT IDENTITY dashboard panel (direction 10).

The panel is the dashboard's read of what one execution outcome credits, at
which tick, how many times, and against which prediction:

  DEP-041  RESOLVED (iteration-055): ExecutionReport.report_id is the batch
           ordinal and the agent stamps _last_consumed_report_id, so an idle
           tick credits nothing.  The panel keeps per-agent counter deltas and
           attributes them to the consume tick (on_consume) or to idle ticks.
           ``report_id == 0`` (no identity) is the legacy replay path.
  DEP-042  OPEN: the calibrator's prediction is the outcome —
           record(success_rate, True), calibrate(success_rate, success_rate >=
           0.8); the recording block is gated on total_predictions > 0, so a
           cold calibrator gets 0 predictions forever.
  DEP-043  OPEN: adaptive damping is clocked by feedback events, not ticks.

The numbers are pinned against the framework probe
(``examples/credit_assignment_probe.py`` cells B/F/G): the panel and the probe
measure the same run with the same seed (3 calibrator pairs, 5 successful
actions, 20 idle ticks).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.server import (  # noqa: E402
    LiveAgent,
    _CREDIT_LEDGER,
    _credit_state,
    extract_agent_state,
)
from isonome.agent import IsonomeAgent  # noqa: E402
from isonome.cognition.pillar import CognitionPillar  # noqa: E402
from isonome.equilibrium import AdaptiveDampingController  # noqa: E402
from isonome.praxis.orchestrator import Action, ActionRisk, RetryPolicy  # noqa: E402
from isonome.praxis.pillar import PraxisPillar  # noqa: E402
from isonome.types import Feedback, Pillar, Signal, Task  # noqa: E402

_DASHBOARD_HTML = _PROJECT_ROOT / "dashboard" / "index.html"
_PROBE = _PROJECT_ROOT / "examples" / "credit_assignment_probe.py"
_SEED = 3
_IDLE_TICKS = 20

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
if (typeof sandbox.renderCredit !== "function") {
  throw new Error("renderCredit is not defined in index.html");
}
sandbox.renderCredit(payload);
process.stdout.write(JSON.stringify({
  badge: get("credit-badge").textContent,
  badgeClass: get("credit-badge").className,
  report: get("credit-report").textContent,
  consumed: get("credit-consumed").textContent,
  idleTicks: get("credit-idle-ticks").textContent,
  mult: get("credit-mult").textContent,
  onAdj: get("credit-on-adj").textContent,
  onCal: get("credit-on-cal").textContent,
  onTt: get("credit-on-tt").textContent,
  idleAdj: get("credit-idle-adj").textContent,
  idleCal: get("credit-idle-cal").textContent,
  idleTt: get("credit-idle-tt").textContent,
  preds: get("credit-preds").textContent,
  cold: get("credit-cold").textContent,
  conflict: get("credit-conflict").textContent,
  derived: get("credit-derived").textContent,
  allTrue: get("credit-alltrue").textContent,
  tick: get("credit-tick").textContent,
  feedback: get("credit-feedback").textContent,
  boosted: get("credit-boosted").textContent,
  damp: get("credit-damp").textContent,
  silent: get("credit-silent").textContent,
  cooldown: get("credit-cooldown").textContent,
  warning: get("credit-warning").textContent,
  warningDisplay: get("credit-warning").style.display,
  flags: get("credit-flags").innerHTML,
  thead: get("credit-thead").innerHTML,
  tbody: get("credit-tbody").innerHTML,
  note: get("credit-note").textContent,
}));
"""


def _node_available() -> bool:
    return shutil.which("node") is not None


@pytest.fixture(scope="module")
def probe_results():
    """The framework probe's own measurement of the same seeded run."""
    proc = subprocess.run(
        [sys.executable, str(_PROBE), "--json"],
        capture_output=True, text=True, timeout=180, cwd=str(_PROJECT_ROOT),
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout)


# ── Agent fixtures ────────────────────────────────────────────────


def _agent(n_actions: int = 5, *, fail: bool = False, warm: int = _SEED,
           event_log: bool = True):
    def executor(action: Action) -> str:
        if fail:
            raise RuntimeError("credit-viz failure")
        return "ok"

    cognition = CognitionPillar(name="thinker", token_capacity=4096)
    praxis = PraxisPillar(name="doer", executor_fn=executor)
    agent = IsonomeAgent(
        name="credit-viz", cognition=cognition, praxis=praxis,
        enable_event_log=event_log,
    )
    agent.start()
    for _ in range(warm):
        cognition.reasoning.calibrator.record(0.8, True)
    for i in range(n_actions):
        praxis.orchestrator.register_action(
            Action(description=f"act{i}", tool_name="probe", params={},
                   risk=ActionRisk.LOW, retry_policy=RetryPolicy(max_retries=0))
        )
    _CREDIT_LEDGER.clear()
    return agent, cognition, praxis


def _fire(agent: IsonomeAgent) -> None:
    agent.send_signal(
        Signal(source=Pillar.COGNITION, target=Pillar.PRAXIS,
               kind="execute_pending", payload={})
    )


def _run_one_outcome(idle_ticks: int, *, fail: bool = False, warm: int = _SEED):
    agent, cognition, praxis = _agent(warm=warm, fail=fail)
    agent.submit_task(Task(description="analyze the logs and produce a report"))
    _credit_state(agent)  # baseline read (tick 0)
    _fire(agent)
    agent.tick()
    first = _credit_state(agent)
    for _ in range(idle_ticks):
        agent.tick()
    _credit_state(agent)
    return first, _credit_state(agent), agent, cognition


# ── Server-side block ─────────────────────────────────────────────


class TestCreditContract:
    def test_fresh_agent_reports_no_report_and_no_credits(self):
        agent, _, _ = _agent(n_actions=0, warm=0)
        block = _credit_state(agent)
        assert block["available"] is True
        assert block["report"] is None
        assert block["consumed_id"] == 0
        assert block["consumed"] is False
        assert block["on_consume"] is None
        assert block["idle"]["ticks"] == 0
        assert block["credit_multiplier"] is None
        assert block["flags"] == {"dep041": False, "dep042": True, "dep043": False}

    def test_one_outcome_credits_each_channel_once(self, probe_results):
        """DEP-041: the consume tick is the only credit tick (probe cell B/F)."""
        first, _, _, _ = _run_one_outcome(idle_ticks=0)
        probe_b = probe_results["B_replay"]
        assert first["report"]["id"] == probe_b["report_id_after_exec"] == 1
        assert first["consumed_id"] == 1
        assert first["consumed"] is True
        assert first["on_consume"] == probe_b["credits_on_exec_tick"]
        assert first["on_consume"] == {
            "default_adjustments": 3,
            "calibrator_records": 2,
            "task_type_observations": 1,
        }
        assert first["flags"]["dep041"] is False
        assert first["credit_multiplier"] == 1.0

    def test_idle_ticks_add_no_credit(self, probe_results):
        _, after, agent, _ = _run_one_outcome(idle_ticks=_IDLE_TICKS)
        probe_b = probe_results["B_replay"]
        probe_f = probe_results["F_ledger"]
        assert after["idle"]["ticks"] == _IDLE_TICKS
        assert after["idle"]["credits"] == {
            "default_adjustments": 0,
            "calibrator_records": 0,
            "task_type_observations": 0,
        }
        assert after["credit_multiplier"] == probe_b["credit_multiplier"] == 1.0
        # the probe's idempotent_channels counts the same three channels
        assert probe_f["idempotent_channels"] == 3
        assert all(v == 0.0 for v in after["idle"]["per_tick"].values())
        assert after["flags"]["dep041"] is False
        assert agent._last_consumed_report_id == 1

    def test_credit_state_is_read_only(self):
        agent, _, praxis = _agent()
        agent.submit_task(Task(description="analyze the logs and produce a report"))
        _fire(agent)
        agent.tick()
        before = (
            praxis.last_report.report_id,
            agent._last_consumed_report_id,
            agent._tick_count,
            agent.engine._feedback_count,
        )
        for _ in range(3):
            _credit_state(agent)
        after = (
            praxis.last_report.report_id,
            agent._last_consumed_report_id,
            agent._tick_count,
            agent.engine._feedback_count,
        )
        assert after == before


class TestLegacyIdentity:
    def test_report_id_zero_replays(self, probe_results):
        """The id-0 branch is the pre-fix path: credits keep landing."""
        agent, _, praxis = _agent()
        agent.submit_task(Task(description="analyze the logs and produce a report"))
        _credit_state(agent)
        _fire(agent)
        agent.tick()
        _credit_state(agent)
        # Strip the identity: this is a hand-built / legacy report.
        praxis.last_report.report_id = 0
        agent._last_consumed_report_id = 0
        for _ in range(6):
            agent.tick()
        block = _credit_state(agent)
        assert block["report"]["id"] == 0
        assert block["consumed"] is False
        assert block["idle"]["credits"]["calibrator_records"] == 6 * 2
        assert block["flags"]["dep041"] is True
        assert probe_results["G_identity"]["legacy_replays"] is True


class TestCalibrationLabel:
    def test_cold_calibrator_is_starved(self):
        """DEP-042: the recording gate is total_predictions > 0."""
        first, after, _, cognition = _run_one_outcome(idle_ticks=3, warm=0)
        assert first["calibrator"]["cold_start"] is True
        assert first["calibrator"]["total_predictions"] == 0
        assert first["flags"]["dep042"] is True
        assert cognition.reasoning.calibrator.total_predictions == 0
        # no calibrator credits at all, while the set point moved
        assert first["on_consume"]["calibrator_records"] == 0
        assert first["on_consume"]["default_adjustments"] > 0

    def test_success_batch_writes_constant_true_outcomes(self):
        first, _, _, _ = _run_one_outcome(idle_ticks=0)
        cal = first["calibrator"]
        assert [p for p, o in cal["last_write"]] == [1.0, 1.0]
        assert all(o is True for _, o in cal["last_write"])
        assert cal["all_true"] is True
        assert cal["derived_labels"] == 2  # both outcomes == (pred >= 0.8)
        assert first["flags"]["dep042"] is True

    def test_failing_batch_writes_the_same_prediction_both_ways(self):
        first, _, _, _ = _run_one_outcome(idle_ticks=0, fail=True)
        cal = first["calibrator"]
        # (0.0, True) from the aggregate record and (0.0, False) from calibrate()
        assert [0.0, True] in cal["last_write"]
        assert [0.0, False] in cal["last_write"]
        assert cal["conflict"] is True
        assert first["flags"]["dep042"] is True


class TestFeedbackEventClock:
    def test_damping_boost_survives_silent_ticks(self):
        agent, _, _ = _agent(n_actions=0, warm=0)
        engine = agent.engine
        engine._adaptive_damping = AdaptiveDampingController()
        for axis in engine._axes.values():
            engine._adaptive_damping.register_axis(axis.id, axis.damping)
        axis_id = "sequential_parallel"
        _credit_state(agent)
        # oscillating feedback on one axis boosts its damping
        for i in range(16):
            sign = 0.9 if i % 8 < 4 else -0.9
            engine.apply_feedback(
                Feedback(source=Pillar.COGNITION, tension_axis_id=axis_id,
                         signal=sign, confidence=0.9, reason="oscillate")
            )
        boosted = _credit_state(agent)
        assert boosted["clocks"]["boosted_axes"] >= 1
        assert boosted["clocks"]["max_damping_delta"] > 0
        feedback_at_boost = boosted["clocks"]["feedback"]
        for _ in range(10):
            agent.tick()
        silent = _credit_state(agent)
        assert silent["clocks"]["feedback"] == feedback_at_boost
        assert silent["clocks"]["silent_boosted_ticks"] == 10
        assert silent["flags"]["dep043"] is True

    def test_feedback_every_tick_does_not_count_as_silent(self):
        agent, _, _ = _agent(n_actions=0, warm=0)
        engine = agent.engine
        engine._adaptive_damping = AdaptiveDampingController()
        for axis in engine._axes.values():
            engine._adaptive_damping.register_axis(axis.id, axis.damping)
        axis_id = "sequential_parallel"
        _credit_state(agent)
        for i in range(16):
            sign = 0.9 if i % 8 < 4 else -0.9
            engine.apply_feedback(
                Feedback(source=Pillar.COGNITION, tension_axis_id=axis_id,
                         signal=sign, confidence=0.9, reason="oscillate")
            )
        for _ in range(6):
            engine.apply_feedback(
                Feedback(source=Pillar.COGNITION, tension_axis_id="autonomy_safety",
                         signal=0.0, confidence=0.5, reason="keep the clock moving")
            )
            agent.tick()
            _credit_state(agent)
        block = _credit_state(agent)
        assert block["clocks"]["silent_boosted_ticks"] == 0
        assert block["flags"]["dep043"] is False


class TestLiveAgent:
    def test_live_driver_consumes_one_report(self):
        _CREDIT_LEDGER.clear()
        live = LiveAgent(name="credit-live-agent")
        for _ in range(12):
            live.tick()
            state = live.get_state()
        block = state["credit"]
        assert block["report"]["id"] == 1
        assert block["consumed"] is True
        assert block["on_consume"] is not None
        assert block["on_consume"]["default_adjustments"] > 0
        assert block["on_consume"]["calibrator_records"] == 2
        assert block["idle"]["ticks"] >= 1
        assert block["idle"]["credits"] == {
            "default_adjustments": 0,
            "calibrator_records": 0,
            "task_type_observations": 0,
        }
        assert block["credit_multiplier"] == 1.0
        assert block["attributed"] is True
        assert block["flags"]["dep041"] is False

    def test_live_state_carries_the_block(self):
        _CREDIT_LEDGER.clear()
        live = LiveAgent(name="credit-live-shape")
        live.tick()
        block = extract_agent_state(live.agent)["credit"]
        for key in ("available", "report", "consumed_id", "consumed", "attributed",
                    "counters", "on_consume", "idle", "credit_multiplier", "calibrator",
                    "clocks", "flags"):
            assert key in block, key
        assert set(block["flags"]) == {"dep041", "dep042", "dep043"}

    def test_late_observer_reports_unattributed_not_one_credit(self):
        """A ledger that starts reading after the consume tick cannot claim it.

        The dashboard's demo batch runs at tick 5 and the ledger attributes
        credits from the delta between its own reads, so a reader that starts
        at tick 10 sees consumed_id set, on_consume None and no multiplier.
        The block must say so (``attributed: False``) rather than let the panel
        render "ONE OUTCOME · ONE CREDIT" for a tick it never saw.
        """
        _CREDIT_LEDGER.clear()
        live = LiveAgent(name="credit-late-observer")
        for _ in range(10):
            live.tick()          # no get_state() while the batch is consumed
        block = live.get_state()["credit"]
        assert block["consumed"] is True
        assert block["consumed_id"] == 1
        # Either no delta at all, or a delta of Nones (the first read becomes
        # the baseline); both mean the credit tick was not observed.
        assert block["on_consume"] is None or all(
            v is None for v in block["on_consume"].values()
        )
        assert block["attributed"] is False
        assert block["credit_multiplier"] is None
        assert block["idle"]["ticks"] == 0
        assert block["flags"]["dep041"] is False


# ── Frontend ──────────────────────────────────────────────────────


def _render(payload: dict) -> dict:
    if not _node_available():
        pytest.skip("node is not available")
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        harness = Path(tmp) / "harness.js"
        data = Path(tmp) / "payload.json"
        harness.write_text(_NODE_HARNESS)
        data.write_text(json.dumps(payload))
        proc = subprocess.run(
            ["node", str(harness), str(_DASHBOARD_HTML), str(data)],
            capture_output=True, text=True, timeout=120,
        )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout)


def _live_payload(idle_ticks: int = 6) -> dict:
    _CREDIT_LEDGER.clear()
    live = LiveAgent(name="credit-render-agent")
    state = None
    for _ in range(5 + idle_ticks):
        live.tick()
        state = live.get_state()
    return state


class TestRender:
    def test_panel_renders_one_outcome_one_credit(self):
        out = _render(_live_payload())
        assert out["badge"] == "ONE OUTCOME · ONE CREDIT"
        assert out["badgeClass"] == "desc-badge"
        assert out["report"] == "1"
        assert out["consumed"] == "1"
        assert out["mult"] == "1.00"
        assert out["onCal"] == "2"
        assert out["idleCal"] == "0"
        assert out["idleAdj"] == "0"
        assert int(out["idleTicks"]) >= 1
        assert "DEP-041" in out["flags"]
        assert "credit-flag-clear" in out["flags"]
        assert out["cold"] == "NO"
        assert "Prediction" in out["thead"]
        assert "TRUE" in out["tbody"]
        assert "credit_assignment_probe.py" in out["note"]

    def test_legacy_len0_payload_renders_recredited(self):
        payload = {
            "credit": {
                "available": True,
                "report": {"id": 0, "actions_total": 5, "success_rate": 1.0,
                           "actions_failed": 0},
                "consumed_id": 0,
                "consumed": False,
                "counters": {"default_adjustments": 21, "calibrator_records": 15,
                             "task_type_observations": 6},
                "on_consume": None,
                "idle": {
                    "ticks": 6,
                    "credits": {"default_adjustments": 18,
                                "calibrator_records": 12,
                                "task_type_observations": 6},
                    "per_tick": {"default_adjustments": 3.0,
                                 "calibrator_records": 2.0,
                                 "task_type_observations": 1.0},
                },
                "credit_multiplier": None,
                "calibrator": {"total_predictions": 15, "cold_start": False,
                               "last_write": [[0.0, True], [0.0, False]],
                               "conflict": True, "derived_labels": 2,
                               "all_true": False},
                "clocks": {"tick": 6, "feedback": 0, "boosted_axes": 0,
                           "max_damping_delta": 0.0, "silent_boosted_ticks": 0,
                           "cooldown_enabled": False},
                "flags": {"dep041": True, "dep042": True, "dep043": False},
            }
        }
        out = _render(payload)
        assert out["badge"] == "RE-CREDITED"
        assert out["badgeClass"] == "desc-badge desc-over"
        assert out["idleAdj"] == "18"
        assert out["conflict"] == "YES"
        assert "RE-CREDITED (DEP-041)" in out["warning"]
        assert "CONFLICTING LABELS (DEP-042)" in out["warning"]
        assert out["warningDisplay"] == "block"
        assert "credit-flag-active" in out["flags"]
        assert "FALSE" in out["tbody"]

    def test_missing_block_renders_no_data(self):
        out = _render({"credit": None})
        assert out["badge"] == "NO DATA"
        assert out["note"] == "No credit block in this tick."
        assert out["mult"] == "--"

    def test_consumed_without_observation_renders_unattributed(self):
        """A dashboard opened after the consume tick must not claim the credit."""
        payload = {
            "credit": {
                "available": True,
                "report": {"id": 1, "actions_total": 5, "success_rate": 1.0,
                           "actions_failed": 0},
                "consumed_id": 1,
                "consumed": True,
                "attributed": False,
                "counters": {"default_adjustments": 3, "calibrator_records": 5,
                             "task_type_observations": 1},
                "on_consume": None,
                "idle": {"ticks": 0, "credits": {}, "per_tick": {}},
                "credit_multiplier": None,
                "calibrator": {"total_predictions": 5, "cold_start": False,
                               "last_write": [], "conflict": False,
                               "derived_labels": 0, "all_true": False},
                "clocks": {"tick": 10, "feedback": 20, "boosted_axes": 0,
                           "max_damping_delta": 0.0, "silent_boosted_ticks": 0,
                           "cooldown_enabled": False},
                "flags": {"dep041": False, "dep042": False, "dep043": False},
            }
        }
        out = _render(payload)
        assert out["badge"] == "UNATTRIBUTED"
        assert out["badgeClass"] == "desc-badge desc-over"
        assert out["report"] == "1"
        assert out["consumed"] == "1"
        assert out["mult"] == "--"
        assert out["warningDisplay"] == "block"
        assert "CONSUMED BEFORE OBSERVATION" in out["warning"]
        assert "ONE OUTCOME · ONE CREDIT" not in out["badge"]

    def test_cold_calibrator_warning_renders(self):
        payload = {
            "credit": {
                "available": True,
                "report": {"id": 1, "actions_total": 5, "success_rate": 1.0,
                           "actions_failed": 0},
                "consumed_id": 0,
                "consumed": False,
                "counters": {"default_adjustments": 3, "calibrator_records": 0,
                             "task_type_observations": 1},
                "on_consume": {"default_adjustments": 3, "calibrator_records": 0,
                               "task_type_observations": 1},
                "idle": {"ticks": 0, "credits": {}, "per_tick": {}},
                "credit_multiplier": 1.0,
                "calibrator": {"total_predictions": 0, "cold_start": True,
                               "last_write": [], "conflict": False,
                               "derived_labels": 0, "all_true": False},
                "clocks": {"tick": 1, "feedback": 0, "boosted_axes": 0,
                           "max_damping_delta": 0.0, "silent_boosted_ticks": 0,
                           "cooldown_enabled": False},
                "flags": {"dep041": False, "dep042": True, "dep043": False},
            }
        }
        out = _render(payload)
        assert out["badge"] == "UNCONSUMED"
        assert out["cold"] == "YES"
        assert "COLD CALIBRATOR (DEP-042)" in out["warning"]
        assert "No calibrator write yet." in out["tbody"]
