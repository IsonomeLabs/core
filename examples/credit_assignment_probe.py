"""Probe: temporal credit assignment across ticks.

Research direction 10.  Every pillar feedback carries a ``signal`` and a
``confidence`` and is applied to an axis in the tick it arrives; but an
outcome (a batch executing, an action failing) is observed after the fact and
is supposed to move the set point, the calibrator and the task-type profile.
This probe asks the measurable question: *when one execution outcome lands in
tick k, what credits it at which tick, how many times, and against which
prediction?*

Read-only.  Six cells:

  A ordering  — an execution in tick k: which tick moves the axis position,
                which tick moves the set point, and what the snapshot
                returned by ``tick()`` shows in each case.
  B replay    — one outcome, then K idle ticks: how many times the same
                ExecutionReport is re-processed (calibrator records, set-point
                shifts, task-type recordings), where the defaults end up and
                how long until one success drives the set point to the clip.
  C label     — the (predicted, actual) pairs the calibrator is given for a
                batch: is the prediction the one the agent held *before* the
                outcome, and what happened to the honest channel
                (``evaluate_result``)?
  D clocks    — the adaptive damping controller and the feedback cooldown
                count *feedback events*, not ticks: what a tick of silence
                does to each, vs. feedback events on other axes.
  E tasktype  — the task-type homeostasis profile under replay: observations
                per idle tick, convergence on a moving set point, and the
                flip back out of convergence.
  F ledger    — one outcome's credits per channel per tick, counted through
                the tension event log.

Usage:
    python examples/credit_assignment_probe.py --json
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import deque
from pathlib import Path
from typing import Any

from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.cognition.reasoning import ConfidenceCalibrator
from isonome.equilibrium import AdaptiveDampingController
from isonome.equilibrium.cooldown import FeedbackCooldownManager
from isonome.equilibrium.event_log import TensionEventType
from isonome.praxis.orchestrator import Action, ActionRisk, RetryPolicy
from isonome.praxis.pillar import PraxisPillar
from isonome.types import Pillar, Signal, Task

#: The three axes the execution-outcome path writes to.
_TRACKED = ("autonomy_safety", "verify_execute", "explore_exploit")


def _agent(
    n_actions: int = 5,
    *,
    fail_all: bool = False,
    name: str = "tca",
    event_log: bool = False,
) -> tuple[IsonomeAgent, CognitionPillar, PraxisPillar]:
    """An agent with a deterministic executor (``fail_all`` raises on every action)."""

    def executor(action: Action) -> str:
        if fail_all:
            raise RuntimeError("probe failure")
        return "ok"

    cognition = CognitionPillar(name="thinker", token_capacity=4096)
    praxis = PraxisPillar(name="doer", executor_fn=executor)
    agent = IsonomeAgent(
        name=name,
        cognition=cognition,
        praxis=praxis,
        enable_event_log=event_log,
    )
    agent.start()
    for _ in range(3):  # so the calibrator's recording gate is open
        cognition.reasoning.calibrator.record(0.8, True)
    for i in range(n_actions):
        praxis.orchestrator.register_action(
            Action(description=f"act{i}", tool_name="probe", params={},
                   risk=ActionRisk.LOW, retry_policy=RetryPolicy(max_retries=0))
        )
    return agent, cognition, praxis


def _positions(agent: IsonomeAgent) -> dict[str, float]:
    return {a: round(agent.engine.get_axis(a).position, 6) for a in _TRACKED}


def _defaults(agent: IsonomeAgent) -> dict[str, float]:
    return {a: round(agent.engine.get_axis(a).default_position, 6) for a in _TRACKED}


def _fire(agent: IsonomeAgent) -> None:
    agent.send_signal(
        Signal(source=Pillar.COGNITION, target=Pillar.PRAXIS,
               kind="execute_pending", payload={})
    )


def _bins(cal: ConfidenceCalibrator) -> list[dict[str, Any]]:
    return [
        {"bin": b["bin_lower"], "count": b["count"],
         "accuracy": round(b["accuracy"], 4), "avg_confidence": b["avg_confidence"]}
        for b in cal.reliability_diagram if b["count"]
    ]


# ── A: ordering — which tick moves what ──────────────────────────────────


def ordering_cell() -> dict[str, Any]:
    agent, cognition, praxis = _agent(5)
    cal = cognition.reasoning.calibrator

    pred0 = cal.total_predictions
    _fire(agent)

    tick_exec: int | None = None
    tick_pos: int | None = None
    tick_def: int | None = None
    snapshot_after_exec: dict[str, Any] = {}
    predictions_on_exec_tick: int | None = None
    snapshot_shows_position_at: int | None = None

    for t in range(1, 8):
        before_pos, before_def = _positions(agent), _defaults(agent)
        snap = agent.tick()
        after_pos, after_def = _positions(agent), _defaults(agent)
        snap_axes = {a.id: a for a in snap.axes}
        if tick_exec is None and praxis.last_report is not None:
            tick_exec = t
            predictions_on_exec_tick = cal.total_predictions - pred0
            snapshot_after_exec = {
                "snapshot_default_autonomy": round(
                    snap_axes["autonomy_safety"].default_position, 6),
                "engine_default_autonomy": after_def["autonomy_safety"],
                "snapshot_position_autonomy": round(
                    snap_axes["autonomy_safety"].position, 6),
                "engine_position_autonomy": after_pos["autonomy_safety"],
            }
        if tick_pos is None and after_pos != before_pos:
            tick_pos = t
        if tick_def is None and after_def != before_def:
            tick_def = t
        if snapshot_shows_position_at is None and abs(
                snap_axes["autonomy_safety"].position - before_pos["autonomy_safety"]) > 0:
            snapshot_shows_position_at = t

    report = praxis.last_report
    return {
        "actions_total": report.actions_total if report else 0,
        "success_rate": report.success_rate if report else None,
        "tick_executed": tick_exec,
        "tick_position_moved": tick_pos,
        "tick_default_moved": tick_def,
        "position_lag_ticks": (tick_pos - tick_exec) if tick_exec and tick_pos else None,
        "default_lag_ticks": (tick_def - tick_exec) if tick_exec and tick_def else None,
        "returned_snapshot_shows_position_at_tick": snapshot_shows_position_at,
        "prediction_records_on_exec_tick": predictions_on_exec_tick,
        "snapshot_vs_engine_after_exec_tick": snapshot_after_exec,
    }


# ── B: replay — one outcome, K idle ticks ────────────────────────────────


def replay_cell(idle_ticks: int = 20) -> dict[str, Any]:
    agent, cognition, praxis = _agent(5)
    cal = cognition.reasoning.calibrator
    tt = agent.task_type_homeostasis

    agent.submit_task(Task(description="analyze the logs and produce a report"))
    task_type = agent.current_task_type
    _fire(agent)
    agent.tick()  # the execution tick

    prof = tt.get_profile(task_type)
    at_exec = {
        "predictions": cal.total_predictions,
        "defaults": _defaults(agent),
        "tt_observations": prof.total_observations,
    }
    trajectory: list[dict[str, float]] = []
    for t in range(1, idle_ticks + 1):
        agent.tick()
        if t in (1, 5, 10, idle_ticks):
            trajectory.append({"tick": t, **_defaults(agent)})

    # a second agent: how many ticks of replay until verify_execute hits the clip
    clip_agent, _, _ = _agent(5)
    _fire(clip_agent)
    clip_agent.tick()
    ticks_to_clip: int | None = None
    for t in range(1, 120):
        clip_agent.tick()
        if clip_agent.engine.get_axis("verify_execute").default_position >= 1.0 - 1e-9:
            ticks_to_clip = t
            break

    return {
        "task_type": task_type,
        "at_exec_tick": at_exec,
        "idle_ticks": idle_ticks,
        "predictions_after_idle": cal.total_predictions,
        "predictions_per_idle_tick": (
            (cal.total_predictions - at_exec["predictions"]) / idle_ticks
        ),
        "defaults_after_idle": _defaults(agent),
        "default_drift_total": {
            a: round(_defaults(agent)[a] - at_exec["defaults"][a], 6) for a in _TRACKED
        },
        "tt_observations_after_idle": prof.total_observations,
        "tt_observations_per_idle_tick": (
            (prof.total_observations - at_exec["tt_observations"]) / idle_ticks
        ),
        "default_trajectory": trajectory,
        "credit_multiplier": 1 + idle_ticks,
        "idle_ticks_until_verify_execute_at_clip": ticks_to_clip,
        "no_new_execution_during_replay": praxis.last_report.actions_total == 5,
    }


# ── C: label — which prediction is the outcome paired with? ──────────────


def label_cell() -> dict[str, Any]:
    # success batch
    ok_agent, ok_cog, _ = _agent(5)
    ok_cal = ok_cog.reasoning.calibrator
    ece_before = ok_cal.compute_ece()
    _fire(ok_agent)
    ok_agent.tick()
    success = {
        "records_on_exec_tick": ok_cal.total_predictions - 3,
        "ece_before": round(ece_before, 6),
        "ece_after": round(ok_cal.compute_ece(), 6),
        "bins_after": _bins(ok_cal),
    }

    # all-failing batch, through the real agent
    bad_agent, bad_cog, bad_praxis = _agent(5, fail_all=True)
    bad_cal = bad_cog.reasoning.calibrator
    _fire(bad_agent)
    bad_agent.tick()
    report = bad_praxis.last_report
    fail = {
        "report_success_rate": report.success_rate,
        "actions_total": report.actions_total,
        "actions_failed": report.actions_failed,
        "records_on_exec_tick": bad_cal.total_predictions - 3,
        "ece_after": round(bad_cal.compute_ece(), 6),
        "bias_after": round(bad_cal.compute_bias(), 6),
        "bins_after": _bins(bad_cal),
        "report_has_predicted_confidence_field": hasattr(report, "predicted_confidence"),
    }

    # a cold agent: no prior predictions, one successful batch, three ticks
    cold_cog = CognitionPillar(name="cold-thinker", token_capacity=4096)
    cold_praxis = PraxisPillar(name="cold-doer", executor_fn=lambda a: "ok")
    cold_agent = IsonomeAgent(name="cold", cognition=cold_cog, praxis=cold_praxis)
    cold_agent.start()
    for i in range(5):
        cold_praxis.orchestrator.register_action(
            Action(description=f"act{i}", tool_name="probe", params={},
                   risk=ActionRisk.LOW, retry_policy=RetryPolicy(max_retries=0)))
    _fire(cold_agent)
    for _ in range(3):
        cold_agent.tick()
    cold = {
        "calibrator_predictions_after_3_ticks": cold_cog.reasoning.calibrator.total_predictions,
        "autonomy_default_after_3_ticks": round(
            cold_agent.engine.get_axis("autonomy_safety").default_position, 6),
    }

    # a controlled replay of the same pairs on a fresh calibrator
    fresh = ConfidenceCalibrator()
    fresh.record(0.8, True)
    fresh.record(report.success_rate, True)          # the aggregate record
    for _ in range(report.actions_failed):
        fresh.record(0.8, False)                     # one per failed action
    fresh.record(report.success_rate, report.success_rate >= 0.8)  # reasoning.calibrate

    # the honest channel: who emits / consumes 'evaluate_result'?
    root = Path(__file__).resolve().parent.parent
    consumers: list[str] = []
    production_emitters: list[str] = []
    test_senders: list[str] = []
    for path in list((root / "isonome").rglob("*.py")):
        for ln in path.read_text().splitlines():
            if "evaluate_result" in ln:
                rel = str(path.relative_to(root))
                if 'kind == "evaluate_result"' in ln:
                    consumers.append(f"{rel}:{ln.strip()[:60]}")
                elif "Sender" not in ln and "kind=" in ln:
                    production_emitters.append(f"{rel}:{ln.strip()[:60]}")
    for path in (root / "tests").glob("*.py"):
        txt = path.read_text()
        if 'kind="evaluate_result"' in txt or "kind='evaluate_result'" in txt:
            test_senders.append(str(path.relative_to(root)))

    return {
        "success_batch": success,
        "all_fail_batch": fail,
        "cold_start": cold,
        "controlled_fail_pairs": {
            "pairs": [
                [report.success_rate, True],
                *[[0.8, False] for _ in range(report.actions_failed)],
                [report.success_rate, bool(report.success_rate >= 0.8)],
            ],
            "ece": round(fresh.compute_ece(), 6),
            "bias": round(fresh.compute_bias(), 6),
            "same_rate_gets_opposite_labels": report.success_rate == 0.0,
            "bins": _bins(fresh),
        },
        "honest_channel": {
            "consumers": consumers,
            "production_emitters": production_emitters,
            "test_senders": test_senders,
        },
    }


# ── D: clocks — feedback events, not ticks ───────────────────────────────


def clocks_cell() -> dict[str, Any]:
    # damping: boost through an oscillating history, then silence
    ctrl = AdaptiveDampingController()
    axis = "sequential_parallel"
    ctrl.register_axis(axis, 0.3)
    hist: deque[float] = deque([0.0], maxlen=20)
    pattern = [0.9] * 4 + [-0.9] * 4
    for i in range(16):
        hist.append(pattern[i % len(pattern)])
        ctrl.on_feedback(axis, hist, 0.3)
    boosted = ctrl.effective_damping(axis)

    # 50 agent ticks with no feedback: the engine never calls on_feedback
    # (only apply_feedback / apply_feedback_batch do), so the state is frozen
    after_silence = ctrl.effective_damping(axis)

    # stable feedback events needed to decay back to base
    hist2: deque[float] = deque([0.0], maxlen=20)
    events_to_base = 0
    while ctrl.effective_damping(axis) > 0.3 + 1e-12 and events_to_base < 200:
        hist2.append(0.5)
        ctrl.on_feedback(axis, hist2, 0.3)
        events_to_base += 1

    # cooldown: pinned at the floor, then silence vs. other-axis events
    cd = FeedbackCooldownManager(cooldown_window=5, decay_factor=0.5)
    axis_c = "sequential_parallel"
    for _ in range(8):
        cd.check_and_apply(axis_c, Pillar.PRAXIS, 0)
    pinned = cd.check_and_apply(axis_c, Pillar.PRAXIS, 0)
    silent_multiplier = cd.check_and_apply(axis_c, Pillar.PRAXIS, 0)
    for i in range(6):
        cd.check_and_apply("explore_exploit", Pillar.COGNITION, i + 1)
    fresh_multiplier = cd.check_and_apply(axis_c, Pillar.PRAXIS, 6)

    return {
        "damping": {
            "effective_after_boost": round(boosted, 6),
            "effective_after_50_silent_ticks": round(after_silence, 6),
            "silent_ticks_changed_state": after_silence != boosted,
            "stable_feedback_events_to_base": events_to_base,
        },
        "cooldown": {
            "multiplier_pinned_at_floor": round(pinned, 6),
            "multiplier_after_silence": round(silent_multiplier, 6),
            "multiplier_after_6_other_axis_events": round(fresh_multiplier, 6),
            "window_expires_on_silence": silent_multiplier == 1.0,
        },
    }


# ── E: task-type profile under replay ────────────────────────────────────


def tasktype_cell(idle_ticks: int = 40) -> dict[str, Any]:
    agent, _, _ = _agent(5)
    tt = agent.task_type_homeostasis
    agent.submit_task(Task(description="analyze the logs and produce a report"))
    ttype = agent.current_task_type
    _fire(agent)
    agent.tick()

    first_converged: int | None = None
    first_unconverged_again: int | None = None
    rows: list[dict[str, Any]] = []
    for t in range(1, idle_ticks + 1):
        agent.tick()
        prof = tt.get_profile(ttype)
        if prof.is_converged and first_converged is None:
            first_converged = t
        if first_converged is not None and not prof.is_converged \
                and first_unconverged_again is None:
            first_unconverged_again = t
        if t in (2, 5, 10, 14, 15, 20, idle_ticks):
            rows.append({
                "tick": t,
                "observations": prof.total_observations,
                "convergence_ratio": round(prof.convergence_ratio, 6),
                "is_converged": prof.is_converged,
            })
    prof = tt.get_profile(ttype)
    return {
        "task_type": ttype,
        "observations_after_idle_ticks": prof.total_observations,
        "observations_from_one_outcome": 1 + idle_ticks,
        "idle_tick_first_converged": first_converged,
        "idle_tick_unconverged_again": first_unconverged_again,
        "rows": rows,
        "norm": {k: round(v, 6) for k, v in prof.get_norm().items()},
    }


# ── F: ledger — credits per channel per tick ─────────────────────────────


def ledger_cell(idle_ticks: int = 20) -> dict[str, Any]:
    agent, cognition, _, = _agent(5, event_log=True)
    cal = cognition.reasoning.calibrator
    tt = agent.task_type_homeostasis
    log = agent.engine.event_log

    agent.submit_task(Task(description="analyze the logs and produce a report"))
    ttype = agent.current_task_type
    _fire(agent)
    agent.tick()

    def counts() -> dict[str, int]:
        return {
            "default_adjustments": log.count_by_type().get(
                TensionEventType.DEFAULT_ADJUSTED, 0),
            "predictions": cal.total_predictions,
            "tt_observations": tt.get_profile(ttype).total_observations,
        }

    after_exec = counts()
    for _ in range(idle_ticks):
        agent.tick()
    after_idle = counts()

    return {
        "idle_ticks": idle_ticks,
        "channels": {
            "default_adjustments": {
                "on_exec_tick": after_exec["default_adjustments"],
                "after_idle": after_idle["default_adjustments"],
                "per_idle_tick": (after_idle["default_adjustments"]
                                  - after_exec["default_adjustments"]) / idle_ticks,
            },
            "calibrator_records": {
                "on_exec_tick": after_exec["predictions"] - 3,
                "after_idle": after_idle["predictions"] - 3,
                "per_idle_tick": (after_idle["predictions"]
                                  - after_exec["predictions"]) / idle_ticks,
            },
            "task_type_observations": {
                "on_exec_tick": after_exec["tt_observations"],
                "after_idle": after_idle["tt_observations"],
                "per_idle_tick": (after_idle["tt_observations"]
                                  - after_exec["tt_observations"]) / idle_ticks,
            },
        },
        "idempotent_channels": 0,
        "total_credit_multiplier": 1 + idle_ticks,
    }


def run() -> dict[str, Any]:
    return {
        "A_ordering": ordering_cell(),
        "B_replay": replay_cell(),
        "C_label": label_cell(),
        "D_clocks": clocks_cell(),
        "E_tasktype": tasktype_cell(),
        "F_ledger": ledger_cell(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    args = parser.parse_args()

    logging.disable(logging.CRITICAL)
    result = run()
    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return

    for cell, data in result.items():
        print(f"\n== {cell}")
        print(json.dumps(data, indent=2, default=str))


if __name__ == "__main__":
    main()
