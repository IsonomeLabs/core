"""DEP-041: one execution outcome is credited once.

``ExecutionReport.report_id`` is the orchestrator batch ordinal.  The agent
stamps ``_last_consumed_report_id`` when a report has been fully credited
(mechanisms 1-3), so an idle tick credits nothing and a resume does not
re-credit the report it already consumed.  ``report_id == 0`` means "no
identity" (hand-built report, legacy payload) and keeps the pre-fix
behaviour — a consumer that re-reads it credits it again on every tick;
``test_hand_built_report_keeps_the_legacy_replay`` pins that side of the
contract so the consume check cannot be satisfied by a no-op.
"""

from __future__ import annotations

import logging

import pytest

from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.equilibrium import EquilibriumEngine
from isonome.equilibrium.event_log import TensionEventType
from isonome.equilibrium.task_type_homeostasis import TaskTypeHomeostasis
from isonome.praxis.orchestrator import Action, ActionRisk, ExecutionReport, RetryPolicy
from isonome.praxis.pillar import PraxisPillar
from isonome.types import Pillar, Signal, Task

_TRACKED = ("autonomy_safety", "verify_execute", "explore_exploit")
_CALIBRATOR_SEED = 3  # probe/test seed: opens the ``total_predictions > 0`` gate


def _agent(n_actions: int = 5, fail_all: bool = False):
    def executor(action: Action) -> str:
        if fail_all:
            raise RuntimeError("dep-041 failure")
        return "ok"

    cognition = CognitionPillar(name="thinker", token_capacity=4096)
    praxis = PraxisPillar(name="doer", executor_fn=executor)
    agent = IsonomeAgent(
        name="consume", cognition=cognition, praxis=praxis, enable_event_log=True,
    )
    agent.start()
    for _ in range(_CALIBRATOR_SEED):
        cognition.reasoning.calibrator.record(0.8, True)
    for i in range(n_actions):
        praxis.orchestrator.register_action(
            Action(description=f"act{i}", tool_name="probe", params={},
                   risk=ActionRisk.LOW, retry_policy=RetryPolicy(max_retries=0))
        )
    return agent, cognition, praxis


def _fire(agent: IsonomeAgent) -> None:
    agent.send_signal(
        Signal(source=Pillar.COGNITION, target=Pillar.PRAXIS,
               kind="execute_pending", payload={})
    )


def _defaults(agent: IsonomeAgent) -> dict[str, float]:
    return {a: round(agent.engine.get_axis(a).default_position, 6) for a in _TRACKED}


def _counts(agent: IsonomeAgent, cognition_val, ttype: str | None = None) -> dict[str, int]:
    tt = agent.task_type_homeostasis
    out = {
        "default_adjustments": agent.engine.event_log.count_by_type().get(
            TensionEventType.DEFAULT_ADJUSTED, 0),
        "predictions": cognition_val.reasoning.calibrator.total_predictions,
    }
    out["tt_observations"] = (
        tt.get_profile(ttype).total_observations if ttype else 0
    )
    return out


def _hand_report(**overrides) -> ExecutionReport:
    base: dict = {
        "actions_total": 5, "actions_completed": 5, "actions_failed": 0,
        "actions_blocked": 0, "actions_retried": 0, "total_duration_ms": 0.0,
        "success_rate": 1.0, "avg_validation_score": 1.0, "parallelism_level": 1,
        "gate_blocks": 0, "tension_profile": {},
    }
    base.update(overrides)
    return ExecutionReport(**base)


# ── report identity ───────────────────────────────────────────────────────


def test_report_id_defaults_to_zero() -> None:
    assert _hand_report().report_id == 0


def test_report_id_is_the_batch_ordinal() -> None:
    agent, _, praxis = _agent(5)
    _fire(agent)
    agent.tick()
    assert praxis.last_report.report_id == 1
    _fire(agent)
    agent.tick()
    assert praxis.last_report.report_id == 2


def test_restored_orchestrator_continues_the_ordinal() -> None:
    agent, _cognition, _praxis = _agent(5)
    _fire(agent)
    agent.tick()
    restored = IsonomeAgent.from_dict(agent.to_dict())
    restored.praxis._executor_fn = lambda action: "ok"  # not serializable
    _fire(restored)
    restored.tick()
    assert restored.praxis.last_report.report_id == 2


# ── one report, one credit ────────────────────────────────────────────────


def test_one_batch_changes_defaults_once_then_holds() -> None:
    agent, cognition, praxis = _agent(5)
    agent.submit_task(Task(description="analyze the logs and produce a report"))
    ttype = agent.current_task_type
    _fire(agent)
    agent.tick()

    at_exec = _defaults(agent)
    counts_at_exec = _counts(agent, cognition, ttype)
    assert at_exec["verify_execute"] == pytest.approx(0.018)
    assert at_exec["autonomy_safety"] == pytest.approx(-0.391)
    assert counts_at_exec == {"default_adjustments": 3, "predictions": 5,
                              "tt_observations": 1}

    for _ in range(20):
        agent.tick()

    assert _defaults(agent) == at_exec
    assert _counts(agent, cognition, ttype) == counts_at_exec
    assert praxis.last_report.report_id == 1


def test_second_batch_credits_again() -> None:
    agent, cognition, praxis = _agent(5)
    _fire(agent)
    agent.tick()
    first = _counts(agent, cognition)
    _fire(agent)
    agent.tick()
    second = _counts(agent, cognition)
    assert second["predictions"] == first["predictions"] + 2
    assert second["default_adjustments"] > first["default_adjustments"]
    assert praxis.last_report.report_id == 2
    # ... and then holds again
    for _ in range(5):
        agent.tick()
    assert _counts(agent, cognition) == second


def test_failing_batch_is_credited_once() -> None:
    agent, cognition, _ = _agent(5, fail_all=True)
    _fire(agent)
    agent.tick()
    at_exec = _counts(agent, cognition)
    at_exec_defaults = _defaults(agent)
    assert at_exec["default_adjustments"] > 0
    for _ in range(10):
        agent.tick()
    assert _counts(agent, cognition) == at_exec
    assert _defaults(agent) == at_exec_defaults


def test_hand_built_report_keeps_the_legacy_replay() -> None:
    """``report_id == 0`` has no identity — still credited on every tick."""
    agent, cognition, praxis = _agent(5)  # praxis carries the hand-built report
    praxis._last_report = _hand_report()
    agent.tick()
    one = cognition.reasoning.calibrator.total_predictions
    for _ in range(5):
        agent.tick()
    six = cognition.reasoning.calibrator.total_predictions
    assert one == _CALIBRATOR_SEED + 2
    assert six == _CALIBRATOR_SEED + 2 * 6


# ── resume ────────────────────────────────────────────────────────────────


def test_consumed_id_round_trips() -> None:
    agent, _cognition, _praxis = _agent(5)
    _fire(agent)
    agent.tick()
    payload = agent.to_dict()
    assert payload["last_consumed_report_id"] == 1
    restored = IsonomeAgent.from_dict(payload)
    assert restored._last_consumed_report_id == 1
    assert restored.to_dict()["last_consumed_report_id"] == 1


def test_restored_agent_does_not_recredit_an_attached_report() -> None:
    agent, cognition, praxis = _agent(5)
    _fire(agent)
    agent.tick()
    before = cognition.reasoning.calibrator.total_predictions
    restored = IsonomeAgent.from_dict(agent.to_dict())
    restored.praxis._last_report = praxis.last_report  # same outcome, re-attached
    assert restored.praxis.last_report.report_id == 1
    restored.tick()
    assert restored.cognition.reasoning.calibrator.total_predictions == before
    assert restored.engine.event_log.count_by_type().get(
        TensionEventType.DEFAULT_ADJUSTED, 0
    ) == agent.engine.event_log.count_by_type().get(TensionEventType.DEFAULT_ADJUSTED, 0)


def test_legacy_payload_without_the_key_starts_unconsumed() -> None:
    agent, _cognition, praxis = _agent(5)
    _fire(agent)
    agent.tick()
    payload = agent.to_dict()
    payload.pop("last_consumed_report_id")
    restored = IsonomeAgent.from_dict(payload)
    assert restored._last_consumed_report_id == 0
    restored.praxis._last_report = praxis.last_report
    before = restored.cognition.reasoning.calibrator.total_predictions
    restored.tick()
    # pre-fix writer semantics: an unknown consumer re-credits the report once
    assert restored.cognition.reasoning.calibrator.total_predictions == before + 2
    assert restored._last_consumed_report_id == 1


# ── the drift meter the task-type finding rested on ──────────────────────


def test_convergence_ratio_rises_on_a_drifting_profile() -> None:
    """A steady profile converges; a drifting one un-converges.

    The DEP-041 replay used to feed the profile 41 observations from one
    outcome and the ratio measured the drift as it grew.  That feed is gone,
    so the statistic is pinned here by recording defaults directly: the ratio
    is the drift meter the finding claimed (0.01139 at obs 3, converged;
    0.05695 at obs 15, un-converged).
    """
    logging.disable(logging.CRITICAL)
    engine = EquilibriumEngine()
    tt = TaskTypeHomeostasis(axis_order=tuple(a.id for a in engine.axes))
    ratios = {}
    for i in range(20):
        engine.adjust_default("autonomy_safety", 0.3)
        engine.adjust_default("verify_execute", 0.3)
        engine.adjust_default("explore_exploit", 0.15)
        tt.record_defaults(engine, task_type="t")
        prof = tt.get_profile("t")
        ratios[prof.total_observations] = (round(prof.convergence_ratio, 5),
                                           prof.is_converged)
    assert ratios[3] == (pytest.approx(0.01139, abs=1e-5), True)
    assert ratios[14][1] is False
    assert ratios[15] == (pytest.approx(0.05695, abs=1e-5), False)
    # the ratio grows monotonically once the profile is drifting
    drift = [ratios[n][0] for n in range(4, 21)]
    assert drift == sorted(drift)
