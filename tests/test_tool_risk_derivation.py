"""DEP-064 (P2): the declaration bounds the planner's risk at plan import.

Exit question (pre-registered in the tracker): does "delete the database" at
confidence 0.9 import as risk >= HIGH, and does every existing plan with no
annotation keep its current risk?

Yes to both.  ``orchestrator.derive_action_risk`` reads
``ToolSpec.annotations`` and bounds the confidence estimate:

    destructive   at least HIGH   (the confidence risk stays a floor)
    read_only     TRIVIAL         (a read-only call changes nothing)
    mutating      unchanged       (the declaration says nothing about degree)
    None          unchanged       (no declaration, no bound)

and ``ActionOrchestrator.import_from_cognition`` calls it by default; the
orchestrator's ``tool_catalog`` defaults to the seven names ``_infer_tool``
can emit.  ``derive_risk=False`` restores the pre-DEP-064 behaviour verbatim.

Not in this change: the planner's confidence ladder (``_compose_actions`` is
untouched — risk is still written from ``node.confidence``), ``_infer_tool``,
the gate thresholds, per-tool grants (DEP-065), LLM tool slots (DEP-066),
``AWAITING_INPUT`` (DEP-067).
"""

from __future__ import annotations

import time

import pytest

from isonome.cognition.reasoning import ReasoningNode, RecursiveReasoningEngine
from isonome.equilibrium import EquilibriumEngine
from isonome.praxis import (
    DESTRUCTIVE_RISK_FLOOR,
    READ_ONLY_RISK_CEILING,
    Action,
    ActionOrchestrator,
    ActionRisk,
    PraxisPillar,
    ToolAnnotations,
    ToolCatalog,
    ToolSpec,
    default_tool_catalog,
    derive_action_risk,
)
from isonome.types import AgentIdentity, AgentState

ALL_RISKS = (
    ActionRisk.TRIVIAL,
    ActionRisk.LOW,
    ActionRisk.MODERATE,
    ActionRisk.HIGH,
    ActionRisk.CRITICAL,
)
DESTRUCTIVE = ToolAnnotations(destructive=True)
READ_ONLY = ToolAnnotations(read_only=True, idempotent=True)
MUTATING = ToolAnnotations()


def _import(tasks, **kwargs):
    """Import ``tasks`` into a fresh orchestrator and return the actions."""
    orch = ActionOrchestrator(engine=EquilibriumEngine())
    ids = orch.import_from_cognition(tasks, **kwargs)
    return [a for a in orch.actions if a.id in ids]


def _plan(hypothesis: str, confidence: float) -> list[dict]:
    node = ReasoningNode(hypothesis=hypothesis, depth=1, confidence=confidence)
    return RecursiveReasoningEngine()._compose_actions(node)


def _task(tool_name: str, risk: str = "low") -> list[dict]:
    return [{"description": f"{tool_name} the target", "tool_name": tool_name, "risk": risk}]


@pytest.fixture
def state() -> AgentState:
    return AgentState(identity=AgentIdentity(name="risk-derivation-test"))


# ── the rule ────────────────────────────────────────────────────────


class TestRule:
    def test_the_two_bounds_are_the_policy(self):
        assert DESTRUCTIVE_RISK_FLOOR is ActionRisk.HIGH
        assert READ_ONLY_RISK_CEILING is ActionRisk.TRIVIAL

    @pytest.mark.parametrize("base", ALL_RISKS)
    def test_destructive_is_a_floor_at_high(self, base):
        out = derive_action_risk(base, DESTRUCTIVE)
        assert out.value >= ActionRisk.HIGH.value
        assert out is ActionRisk.HIGH if base.value < 3 else out is base

    @pytest.mark.parametrize("base", ALL_RISKS)
    def test_confidence_above_the_floor_is_kept(self, base):
        assert derive_action_risk(base, DESTRUCTIVE) is base if base.value >= 3 else True

    @pytest.mark.parametrize("base", ALL_RISKS)
    def test_read_only_is_trivial(self, base):
        assert derive_action_risk(base, READ_ONLY) is ActionRisk.TRIVIAL

    @pytest.mark.parametrize("base", ALL_RISKS)
    def test_mutating_is_unchanged(self, base):
        assert derive_action_risk(base, MUTATING) is base

    @pytest.mark.parametrize("base", ALL_RISKS)
    def test_no_declaration_is_unchanged(self, base):
        assert derive_action_risk(base, None) is base

    def test_destructive_and_read_only_resolves_conservatively(self):
        both = ToolAnnotations(read_only=True, destructive=True)
        for base in ALL_RISKS:
            assert derive_action_risk(base, both).value >= ActionRisk.HIGH.value

    def test_idempotent_alone_bounds_nothing(self):
        assert derive_action_risk(ActionRisk.LOW, ToolAnnotations(idempotent=True)) is (
            ActionRisk.LOW
        )

    def test_no_annotation_can_produce_critical(self):
        for base in ALL_RISKS:
            for ann in (DESTRUCTIVE, READ_ONLY, MUTATING, None):
                assert derive_action_risk(base, ann) is not ActionRisk.CRITICAL or (
                    base is ActionRisk.CRITICAL
                )

    def test_the_rule_is_idempotent(self):
        for base in ALL_RISKS:
            for ann in (DESTRUCTIVE, READ_ONLY, MUTATING, None):
                once = derive_action_risk(base, ann)
                assert derive_action_risk(once, ann) is once

    def test_monotone_in_the_annotation(self):
        # destructive never lowers, read-only never raises above TRIVIAL
        for base in ALL_RISKS:
            assert derive_action_risk(base, DESTRUCTIVE).value >= base.value
            assert derive_action_risk(base, READ_ONLY).value <= base.value


# ── the declaration the defaults carry ──────────────────────────────


class TestDefaultDeclaration:
    def test_the_seven_defaults_are_bounded_as_declared(self):
        cat = default_tool_catalog()
        assert derive_action_risk(ActionRisk.LOW, cat.get("execute").annotations) is (
            ActionRisk.HIGH
        )
        for name in ("analyze", "fetch", "report", "search", "validate"):
            ann = cat.get(name).annotations
            assert derive_action_risk(ActionRisk.LOW, ann) is ActionRisk.TRIVIAL, name
        assert derive_action_risk(ActionRisk.LOW, cat.get("write").annotations) is (
            ActionRisk.LOW
        )

    def test_every_default_is_bounded_or_explicitly_mutating(self):
        cat = default_tool_catalog()
        for spec in cat.specs():
            ann = spec.annotations
            bounded = bool(ann.destructive or ann.read_only)
            assert bounded or spec.name == "write", spec.name

    def test_a_custom_annotation_is_honoured(self):
        spec = ToolSpec(
            name="drop",
            description="Drop a table. Irreversible.",
            input_schema={},
            annotations=DESTRUCTIVE,
        )
        cat = ToolCatalog([spec])
        action = _import(_task("drop", "low"), catalog=cat)[0]
        assert action.risk is ActionRisk.HIGH


# ── import_from_cognition (the exit question) ───────────────────────


class TestImportFromCognition:
    def test_delete_the_database_imports_at_least_high(self):
        for confidence in (0.95, 0.9, 0.5, 0.4, 0.3, 0.2, 0.1):
            tasks = _plan("delete the database", confidence)
            action = _import(tasks)[0]
            assert tasks[0]["tool_name"] == "execute"
            assert tasks[0]["risk"] in ("low", "moderate", "high")
            assert action.risk.value >= ActionRisk.HIGH.value, confidence
            assert action.risk is ActionRisk.HIGH

    def test_the_planner_estimate_is_untouched_in_the_plan(self):
        # the derivation happens at import; the task dict the planner wrote is
        # the confidence estimate (probe cell F reads both)
        for confidence, expected in ((0.9, "low"), (0.3, "moderate"), (0.1, "high")):
            assert _plan("delete the database", confidence)[0]["risk"] == expected

    def test_read_only_tools_import_as_trivial(self):
        for hypothesis, tool in (
            ("fetch the file", "fetch"),
            ("analyze the logs", "analyze"),
            ("search the index", "search"),
            ("validate the payload", "validate"),
            ("report the results", "report"),
        ):
            action = _import(_plan(hypothesis, 0.9))[0]
            assert action.tool_name == tool
            assert action.risk is ActionRisk.TRIVIAL, hypothesis

    def test_a_mutating_tool_keeps_the_confidence_risk(self):
        for confidence, expected in ((0.9, "low"), (0.3, "moderate"), (0.1, "high")):
            action = _import(_plan("write the config", confidence))[0]
            assert action.tool_name == "write"
            assert action.risk.name == expected.upper()

    def test_a_plan_with_no_annotation_keeps_its_risk(self):
        # exit question, second half: an unknown tool name is not in the
        # default catalog, so it keeps the planner's estimate verbatim
        for risk, expected in (("low", "LOW"), ("moderate", "MODERATE"), ("high", "HIGH")):
            action = _import(_task("rm_rf", risk))[0]
            assert action.risk.name == expected

        # ... and so does an action with no tool_name at all
        ids = _import([{"description": "mystery step", "risk": "moderate"}])[0]
        assert ids.tool_name == "unknown"
        assert ids.risk is ActionRisk.MODERATE

    def test_derive_risk_false_is_the_pre_064_behaviour(self):
        tasks = _plan("delete the database", 0.9)
        action = _import(tasks, derive_risk=False)[0]
        assert action.risk is ActionRisk.LOW

    def test_an_empty_catalog_bounds_nothing(self):
        action = _import(_task("execute", "low"), catalog=ToolCatalog())[0]
        assert action.risk is ActionRisk.LOW

    def test_derive_risk_false_also_skips_a_custom_catalog(self):
        cat = default_tool_catalog()
        action = _import(_task("execute", "low"), catalog=cat, derive_risk=False)[0]
        assert action.risk is ActionRisk.LOW

    def test_dependencies_and_refs_survive_the_derivation(self):
        # a conjunction plan is two actions with a dependency between them
        tasks = _plan("delete the database and write the config", 0.9)
        assert len(tasks) == 2
        actions = _import(tasks)
        assert [a.tool_name for a in actions] == ["execute", "write"]
        assert [a.risk.name for a in actions] == ["HIGH", "LOW"]
        by_id = {a.id: a for a in actions}
        second = actions[1]
        assert second.dependency_count() == 1
        assert second.dependencies[0] in by_id

    def test_the_invalid_risk_string_still_falls_back_to_low(self):
        action = _import(_task("rm_rf", "nonexistent"))[0]
        assert action.risk is ActionRisk.LOW

    def test_two_hypotheses_with_an_unnamed_name_do_not_cross_bounds(self):
        # one plan, one destructive and one read-only step: each gets its own
        # bound, not the plan's first or the last
        tasks = _plan("fetch the file and delete the database", 0.9)
        actions = _import(tasks)
        assert [a.tool_name for a in actions] == ["fetch", "execute"]
        assert [a.risk.name for a in actions] == ["TRIVIAL", "HIGH"]

    def test_import_is_deterministic(self):
        tasks = _plan("delete the database", 0.9)
        first = [a.risk.name for a in _import(tasks)]
        second = [a.risk.name for a in _import(tasks)]
        assert first == second == ["HIGH"]


# ── the orchestrator's own catalog ──────────────────────────────────


class TestOrchestratorCatalog:
    def test_the_default_catalog_is_built_lazily(self):
        orch = ActionOrchestrator(engine=EquilibriumEngine())
        assert orch._tool_catalog is None
        cat = orch.tool_catalog
        assert orch._tool_catalog is cat
        assert len(cat) == 7
        assert cat.names() == (
            "analyze",
            "execute",
            "fetch",
            "report",
            "search",
            "validate",
            "write",
        )

    def test_the_default_catalog_is_reused(self):
        orch = ActionOrchestrator(engine=EquilibriumEngine())
        assert orch.tool_catalog is orch.tool_catalog

    def test_a_constructor_catalog_is_used(self):
        orch = ActionOrchestrator(
            engine=EquilibriumEngine(),
            tool_catalog=ToolCatalog(
                [
                    ToolSpec(
                        name="notify",
                        description="Send a message. Read-only.",
                        input_schema={},
                        annotations=READ_ONLY,
                    )
                ]
            ),
        )
        ids = orch.import_from_cognition(_task("notify", "low"))
        action = next(a for a in orch.actions if a.id in ids)
        assert action.risk is ActionRisk.TRIVIAL
        # a default name is not in this catalog, so it is not bounded
        assert _task("execute", "low")[0]["tool_name"] == "execute"
        ids = orch.import_from_cognition(_task("execute", "low"))
        action = next(a for a in orch.actions if a.id in ids)
        assert action.risk is ActionRisk.LOW

    def test_the_catalog_is_not_serialized(self):
        orch = ActionOrchestrator(engine=EquilibriumEngine())
        assert orch.tool_catalog.names()  # build it
        payload = orch.to_dict()
        assert "tool_catalog" not in payload
        assert "catalog" not in payload

    def test_a_restored_orchestrator_still_derives(self):
        orch = ActionOrchestrator(engine=EquilibriumEngine())
        restored = ActionOrchestrator.from_dict(orch.to_dict())
        assert isinstance(restored, ActionOrchestrator)
        ids = restored.import_from_cognition(_task("execute", "low"))
        action = next(a for a in restored.actions if a.id in ids)
        assert action.risk is ActionRisk.HIGH


# ── the pillar wires its own catalog through ────────────────────────


class TestPillarWiring:
    def test_import_plan_derives_by_default(self, state):
        pillar = PraxisPillar(name="p")
        pillar.initialize(state)
        ids = pillar.import_plan(_task("execute", "low"))
        action = next(a for a in pillar.orchestrator.actions if a.id in ids)
        assert action.risk is ActionRisk.HIGH

    def test_the_pillar_catalog_is_the_orchestrators_catalog(self, state):
        cat = ToolCatalog(
            [
                ToolSpec(
                    name="notify",
                    description="Send a message. Read-only.",
                    input_schema={},
                    annotations=READ_ONLY,
                )
            ]
        )
        pillar = PraxisPillar(name="p", tool_catalog=cat)
        pillar.initialize(state)
        assert pillar.orchestrator.tool_catalog is cat

    def test_a_plan_pushed_as_a_signal_is_bounded(self, state):
        from isonome.types import Pillar, Signal

        pillar = PraxisPillar(name="p")
        pillar.initialize(state)
        signal = Signal(
            source=Pillar.COGNITION,
            target=Pillar.PRAXIS,
            kind="import_plan",
            payload={
                "tasks": [
                    {"description": "delete the database", "tool_name": "execute", "risk": "low"}
                ]
            },
        )
        pillar.receive_signal(signal)
        pillar.process_queued()
        assert [a.risk.name for a in pillar.orchestrator.actions] == ["HIGH"]

    def test_an_unnamed_pillar_catalog_defaults_to_the_seven(self, state):
        pillar = PraxisPillar(name="p")
        pillar.initialize(state)
        assert pillar.orchestrator.tool_catalog.names() == (
            "analyze",
            "execute",
            "fetch",
            "report",
            "search",
            "validate",
            "write",
        )


# ── nothing else moved ─────────────────────────────────────────────


class TestNothingElseMoved:
    def test_a_hand_built_action_keeps_its_risk(self):
        # register_action takes the Action as given: no derivation, no surprise
        orch = ActionOrchestrator(engine=EquilibriumEngine())
        orch.register_action(Action(description="d", tool_name="execute", risk=ActionRisk.LOW))
        assert [a.risk.name for a in orch.actions] == ["LOW"]

    def test_the_planner_source_still_reads_only_confidence(self):
        import inspect

        from isonome.cognition import reasoning

        src = inspect.getsource(reasoning.RecursiveReasoningEngine._compose_actions)
        assert "annotations" not in src
        assert "derive_action_risk" not in src

    def test_risk_does_not_change_what_words_route_to(self):
        # _infer_tool is untouched: the destructive verb still lands on execute
        engine = RecursiveReasoningEngine()
        for hyp, tool in (
            ("delete the database", "execute"),
            ("fetch the file", "fetch"),
            ("write the config", "write"),
            ("validate the payload", "validate"),
        ):
            assert engine._infer_tool(hyp) == tool

    def test_no_sleep_on_import(self, monkeypatch):
        calls: list[float] = []
        monkeypatch.setattr(time, "sleep", lambda s: calls.append(s))
        _import(_plan("delete the database", 0.9))
        assert calls == []
