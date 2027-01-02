"""DEP-063 (P1): the dispatcher — two tool names, two callables.

Exit question: do two actions with different ``tool_name`` reach two different
callables with no change to any existing caller?

"With no change to any existing caller" is the other half of the contract:
``execute_batch(executor_fn)`` still routes every action to that one callable,
so every pre-DEP-063 call site keeps its behaviour.  The dispatcher is opt-in
(``handlers=``) and an unroutable name is a typed ``-32602`` failure that is
not retried and does not sleep.

Not in this change (all still open, and asserted absent where it is cheap to):
argument validation against ``input_schema``, annotations → risk (DEP-064),
per-tool grants (DEP-065), LLM tool slots (DEP-066), ``AWAITING_INPUT``
(DEP-067).
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from isonome.praxis import (
    TOOL_NOT_FOUND_CODE,
    Action,
    ActionOrchestrator,
    ActionState,
    ExecutionResult,
    PraxisPillar,
    RetryPolicy,
    ToolDispatcher,
    UnknownToolError,
)
from isonome.praxis.tools import default_tool_catalog
from isonome.types import AgentIdentity, AgentState

# ── helpers ──────────────────────────────────────────────────────────────


def _read(action: Action) -> str:
    return f"read:{action.tool_name}"


def _write(action: Action) -> str:
    return f"wrote:{action.tool_name}"


def _execute(action: Action) -> str:
    return f"execd:{action.tool_name}"


ALL_HANDLERS = {"fetch": _read, "write": _write, "execute": _execute}


@pytest.fixture
def state() -> AgentState:
    return AgentState(identity=AgentIdentity(name="dispatch-test"))


@pytest.fixture
def orch() -> ActionOrchestrator:
    return ActionOrchestrator()


@pytest.fixture
def no_sleep(monkeypatch) -> list[float]:
    """Record sleeps instead of sleeping (an unknown tool must not call it)."""
    calls: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda seconds: calls.append(seconds))
    return calls


# ── ToolDispatcher: routing ──────────────────────────────────────────────


class TestDispatcherRouting:
    def test_two_names_two_callables(self):
        d = ToolDispatcher(ALL_HANDLERS)
        assert d.handler_for("fetch") is _read
        assert d.handler_for("write") is _write
        assert d.handler_for("execute") is _execute

    def test_dispatch_calls_exactly_one_handler_once(self):
        calls: list[tuple[str, str]] = []

        def fetch(action: Action) -> str:
            calls.append(("fetch", action.description))
            return "F"

        def write(action: Action) -> str:
            calls.append(("write", action.description))
            return "W"

        d = ToolDispatcher({"fetch": fetch, "write": write})
        out = d.dispatch(Action(description="read things", tool_name="fetch"))
        assert out == "F"
        assert calls == [("fetch", "read things")]

    def test_resolve_reads_only_tool_name(self):
        # a duck-typed action: the dispatcher never touches anything else
        d = ToolDispatcher({"fetch": _read})
        stub = SimpleNamespace(tool_name="fetch")
        assert d.resolve(stub) is _read

    def test_names_are_sorted_and_iterable(self):
        d = ToolDispatcher(ALL_HANDLERS)
        assert d.names() == ("execute", "fetch", "write")
        assert list(d) == ["execute", "fetch", "write"]
        assert len(d) == 3
        assert "fetch" in d
        assert "delete_database" not in d

    def test_covers_with_and_without_fallback(self):
        assert ToolDispatcher({"fetch": _read}).covers("fetch")
        assert not ToolDispatcher({"fetch": _read}).covers("write")
        assert ToolDispatcher({"fetch": _read}, fallback=_execute).covers("write")

    def test_has_fallback_property(self):
        assert ToolDispatcher({"fetch": _read}).has_fallback is False
        assert ToolDispatcher({}, fallback=_execute).has_fallback is True

    def test_catalog_property_round_trips(self):
        cat = default_tool_catalog()
        d = ToolDispatcher({"fetch": _read}, catalog=cat)
        assert d.catalog is cat


class TestDispatcherUnknownTool:
    def test_unknown_name_raises_typed_error(self):
        d = ToolDispatcher({"fetch": _read, "write": _write})
        with pytest.raises(UnknownToolError) as info:
            d.handler_for("delete_database")
        exc = info.value
        assert exc.tool_name == "delete_database"
        assert exc.code == TOOL_NOT_FOUND_CODE == -32602
        assert exc.known == ("fetch", "write")
        assert "unknown tool" in str(exc)
        assert "delete_database" in str(exc)
        assert "fetch, write" in str(exc)

    def test_unknown_tool_error_is_a_lookup_error(self):
        assert isinstance(UnknownToolError("x"), LookupError)

    def test_unknown_tool_error_message_without_known_names(self):
        exc = UnknownToolError("x")
        assert str(exc) == "unknown tool: 'x'"

    def test_to_error_is_a_jsonrpc_error_object(self):
        exc = UnknownToolError("delete_database", ["fetch", "write"])
        err = exc.to_error()
        assert err["code"] == -32602
        assert err["message"] == str(exc)
        assert err["data"] == {
            "tool_name": "delete_database",
            "known": ["fetch", "write"],
        }

    def test_empty_dispatcher_routes_nothing(self):
        d = ToolDispatcher({})
        with pytest.raises(UnknownToolError):
            d.resolve(Action(description="x", tool_name="fetch"))


class TestDispatcherFallback:
    def test_fallback_serves_an_unhandled_name(self):
        d = ToolDispatcher({"fetch": _read}, fallback=_execute)
        assert d.handler_for("delete_database") is _execute

    def test_handler_wins_over_fallback(self):
        d = ToolDispatcher({"fetch": _read}, fallback=_execute)
        assert d.handler_for("fetch") is _read

    def test_fallback_must_be_callable(self):
        with pytest.raises(TypeError):
            ToolDispatcher({"fetch": _read}, fallback="not-callable")  # type: ignore[arg-type]


class TestDispatcherValidation:
    def test_non_callable_handler_rejected(self):
        with pytest.raises(TypeError):
            ToolDispatcher({"fetch": "nope"})  # type: ignore[dict-item]

    def test_empty_handler_name_rejected(self):
        with pytest.raises(ValueError):
            ToolDispatcher({"": _read})

    def test_non_string_handler_name_rejected(self):
        with pytest.raises(ValueError):
            ToolDispatcher({1: _read})  # type: ignore[dict-item]

    def test_catalog_refuses_a_handler_for_an_undeclared_tool(self):
        cat = default_tool_catalog()
        with pytest.raises(ValueError) as info:
            ToolDispatcher({"delete_database": _execute}, catalog=cat)
        assert "delete_database" in str(info.value)
        assert "undeclared" in str(info.value)

    def test_catalog_accepts_declared_names(self):
        cat = default_tool_catalog()
        d = ToolDispatcher({"fetch": _read, "execute": _execute}, catalog=cat)
        assert d.names() == ("execute", "fetch")

    def test_catalog_refuses_mixed_declared_and_undeclared(self):
        cat = default_tool_catalog()
        with pytest.raises(ValueError) as info:
            ToolDispatcher({"fetch": _read, "rm_rf": _execute}, catalog=cat)
        # only the offending name is reported
        assert "rm_rf" in str(info.value)
        assert "fetch" not in str(info.value)

    def test_catalog_is_opt_in(self):
        # without a catalog a handler for an unlisted name is allowed
        d = ToolDispatcher({"delete_database": _execute})
        assert d.names() == ("delete_database",)


# ── exit question: two actions, two callables, through the orchestrator ──


class TestOrchestratorDispatch:
    def test_exit_question_two_tools_two_callables(self, orch):
        seen: list[str] = []

        def fetch(action: Action) -> str:
            seen.append("fetch")
            return "R"

        def write(action: Action) -> str:
            seen.append("write")
            return "W"

        orch.register_action(Action(description="read the config", tool_name="fetch"))
        orch.register_action(Action(description="write a summary", tool_name="write"))
        report = orch.execute_batch(handlers={"fetch": fetch, "write": write})

        assert report.actions_completed == 2
        assert report.actions_failed == 0
        assert report.unknown_tool_failures == 0
        assert sorted(seen) == ["fetch", "write"]
        outputs = {e["tool_name"]: e["success"] for e in orch.execution_log}
        assert outputs == {"fetch": True, "write": True}

    def test_handler_output_is_the_actions_output(self, orch):
        aid = orch.register_action(Action(description="read", tool_name="fetch"))
        orch.execute_batch(handlers=ALL_HANDLERS)
        assert orch._results[aid][-1].output == "read:fetch"

    def test_legacy_single_executor_unchanged(self, orch):
        """Every pre-DEP-063 caller: one executor_fn serves every action."""
        seen: list[str] = []

        def executor(action: Action) -> str:
            seen.append(action.tool_name)
            return "ok"

        orch.register_action(Action(description="a", tool_name="fetch"))
        orch.register_action(Action(description="b", tool_name="delete_database"))
        report = orch.execute_batch(executor)
        assert report.actions_completed == 2
        assert report.unknown_tool_failures == 0
        assert sorted(seen) == ["delete_database", "fetch"]

    def test_positional_and_keyword_executor_still_work(self, orch):
        orch.register_action(Action(description="a", tool_name="fetch"))
        assert orch.execute_batch(lambda a: "x").actions_completed == 1
        orch2 = ActionOrchestrator()
        orch2.register_action(Action(description="a", tool_name="fetch"))
        assert orch2.execute_batch(executor_fn=lambda a: "x").actions_completed == 1

    def test_handlers_with_executor_fn_falls_back(self, orch):
        seen: list[str] = []

        def fallback(action: Action) -> str:
            seen.append(f"fallback:{action.tool_name}")
            return "F"

        orch.register_action(Action(description="read", tool_name="fetch"))
        orch.register_action(Action(description="odd", tool_name="custom"))
        report = orch.execute_batch(fallback, handlers={"fetch": _read})
        assert report.actions_completed == 2
        assert report.unknown_tool_failures == 0
        assert seen == ["fallback:custom"]

    def test_neither_executor_nor_handlers_raises(self, orch):
        with pytest.raises(ValueError):
            orch.execute_batch()

    def test_handlers_default_is_none_on_the_signature(self):
        import inspect

        params = inspect.signature(ActionOrchestrator.execute_batch).parameters
        assert "handlers" in params
        assert params["handlers"].default is None
        assert params["executor_fn"].default is None

    def test_handler_exception_still_retries(self, orch, no_sleep):
        calls: list[str] = []

        def flaky(action: Action) -> str:
            calls.append("call")
            if len(calls) < 2:
                raise RuntimeError("transient")
            return "ok"

        orch.register_action(
            Action(
                description="flaky",
                tool_name="fetch",
                retry_policy=RetryPolicy(max_retries=2, base_delay=0.0),
            )
        )
        report = orch.execute_batch(handlers={"fetch": flaky})
        assert report.actions_completed == 1
        assert report.actions_retried == 1
        assert report.unknown_tool_failures == 0
        assert calls == ["call", "call"]


class TestOrchestratorUnknownTool:
    def test_unknown_tool_fails_with_32602(self, orch, no_sleep):
        seen: list[str] = []

        def fetch(action: Action) -> str:
            seen.append("fetch")
            return "R"

        orch.register_action(Action(description="read", tool_name="fetch"))
        orch.register_action(
            Action(description="delete the database", tool_name="delete_database")
        )
        report = orch.execute_batch(handlers={"fetch": fetch})

        assert report.actions_completed == 1
        assert report.actions_failed == 1
        assert report.unknown_tool_failures == 1
        assert seen == ["fetch"]  # the unknown action never reached a handler

    def test_unknown_tool_result_carries_code_and_is_not_retryable(
        self, orch, no_sleep
    ):
        aid = orch.register_action(
            Action(description="delete", tool_name="delete_database")
        )
        orch.execute_batch(handlers={"fetch": _read})
        result = orch._results[aid][-1]

        assert isinstance(result, ExecutionResult)
        assert result.success is False
        assert result.error_code == -32602
        assert result.retryable is False
        assert result.attempt == 0
        assert "unknown tool" in result.error

    def test_unknown_tool_is_not_retried_and_does_not_sleep(self, orch, no_sleep):
        aid_r = orch.register_action(
            Action(
                description="delete",
                tool_name="delete_database",
                retry_policy=RetryPolicy(max_retries=5, base_delay=1.0),
            )
        )
        report = orch.execute_batch(handlers={"fetch": _read})

        assert report.actions_failed == 1
        assert report.actions_retried == 0
        assert report.unknown_tool_failures == 1
        assert no_sleep == []  # no backoff: the name has no handler either way
        assert orch.action_states[aid_r] == ActionState.FAILED
        assert len(orch._results[aid_r]) == 1

    def test_unknown_tool_error_is_recorded_in_the_log(self, orch):
        orch.register_action(Action(description="delete", tool_name="rm_rf"))
        orch.execute_batch(handlers={"fetch": _read})
        entry = orch.execution_log[-1]
        assert entry["success"] is False
        assert entry["error_code"] == -32602
        assert entry["attempt"] == 0
        assert "unknown tool: 'rm_rf'" in entry["error"]

    def test_known_tool_log_entry_has_zero_error_code(self, orch):
        orch.register_action(Action(description="read", tool_name="fetch"))
        orch.execute_batch(handlers={"fetch": _read})
        assert orch.execution_log[-1]["error_code"] == 0

    def test_unknown_tool_does_not_complete(self, orch):
        aid = orch.register_action(Action(description="x", tool_name="rm_rf"))
        orch.execute_batch(handlers={"fetch": _read})
        assert aid not in [a.id for a in orch.completed_actions]

    def test_report_default_is_zero(self):
        from isonome.praxis.orchestrator import ExecutionReport

        report = ExecutionReport(
            actions_total=0,
            actions_completed=0,
            actions_failed=0,
            actions_blocked=0,
            actions_retried=0,
            total_duration_ms=0.0,
            success_rate=0.0,
            avg_validation_score=0.0,
            parallelism_level=1,
            gate_blocks=0,
            tension_profile={},
        )
        assert report.unknown_tool_failures == 0

    def test_result_defaults_are_the_pre_dep063_shape(self):
        result = ExecutionResult(
            action_id=Action(description="x", tool_name="fetch").id, success=True
        )
        assert result.error_code == 0
        assert result.retryable is True


# ── the pillar: the production path wires handlers too ───────────────────


class TestPillarHandlers:
    def test_pillar_with_handlers_only_executes(self, state):
        pillar = PraxisPillar(name="executor", handlers=ALL_HANDLERS)
        pillar.initialize(state)
        pillar.orchestrator.register_action(
            Action(
                description="read",
                tool_name="fetch",
                params={"target": "notes://today"},
            )
        )
        report = pillar.execute_pending()
        assert report is not None
        assert report.actions_completed == 1
        assert report.unknown_tool_failures == 0
        assert report.invalid_args_failures == 0

    def test_pillar_with_handlers_routes_per_tool(self, state):
        seen: list[str] = []
        handlers = {
            "fetch": lambda a: seen.append("fetch") or "F",
            "write": lambda a: seen.append("write") or "W",
        }
        pillar = PraxisPillar(name="executor", handlers=handlers)
        pillar.initialize(state)
        pillar.orchestrator.register_action(
            Action(description="r", tool_name="fetch", params={"target": "notes://a"})
        )
        pillar.orchestrator.register_action(
            Action(description="w", tool_name="write", params={"target": "notes://b"})
        )
        pillar.execute_pending()
        assert sorted(seen) == ["fetch", "write"]

    def test_pillar_unknown_tool_is_a_failed_action(self, state):
        pillar = PraxisPillar(name="executor", handlers={"fetch": _read})
        pillar.initialize(state)
        pillar.orchestrator.register_action(
            Action(description="delete", tool_name="delete_database")
        )
        report = pillar.execute_pending()
        assert report is not None
        assert report.actions_failed == 1
        assert report.unknown_tool_failures == 1

    def test_pillar_without_executor_or_handlers_is_a_noop(self, state):
        pillar = PraxisPillar(name="executor")
        pillar.initialize(state)
        pillar.orchestrator.register_action(Action(description="r", tool_name="fetch"))
        assert pillar.execute_pending() is None

    def test_pillar_rejects_a_non_callable_handler_at_construction(self):
        with pytest.raises(TypeError):
            PraxisPillar(name="executor", handlers={"fetch": "nope"})  # type: ignore[dict-item]

    def test_pillar_handlers_with_executor_fn_fallback(self, state):
        pillar = PraxisPillar(
            name="executor",
            executor_fn=lambda a: f"fallback:{a.tool_name}",
            handlers={"fetch": _read},
        )
        pillar.initialize(state)
        pillar.orchestrator.register_action(
            Action(description="r", tool_name="fetch", params={"target": "notes://a"})
        )
        pillar.orchestrator.register_action(Action(description="c", tool_name="custom"))
        report = pillar.execute_pending()
        assert report is not None
        assert report.actions_completed == 2

    def test_serialize_records_handlers_presence(self, state):
        pillar = PraxisPillar(name="executor", handlers={"fetch": _read})
        pillar.initialize(state)
        data = pillar.serialize()
        assert data["_pillar_config"]["has_handlers"] is True

    def test_serialize_records_absence(self, state):
        pillar = PraxisPillar(name="executor", executor_fn=lambda a: "ok")
        pillar.initialize(state)
        assert pillar.serialize()["_pillar_config"]["has_handlers"] is False


# ── scope: what this change deliberately did not do ──────────────────────


class TestScopeBoundary:
    def test_no_catalog_means_no_argument_validation(self):
        """Without a catalog there is no declaration, so params stay unchecked.

        DEP-068: validation requires a schema.  The bare ``handlers=`` call
        attaches none, which is what keeps pre-DEP-068 callers unchanged;
        the catalog path is covered in ``tests/test_tool_args_validation.py``.
        """
        seen: list[dict] = []

        def fetch(action: Action) -> str:
            seen.append(dict(action.params))
            return "R"

        orch = ActionOrchestrator()
        orch.register_action(
            Action(description="r", tool_name="fetch", params={"nonsense": object()})
        )
        report = orch.execute_batch(handlers={"fetch": fetch})
        assert report.actions_completed == 1
        assert "nonsense" in seen[0]

    def test_action_is_still_twelve_fields_with_bare_tool_name(self):
        fields = sorted(Action.__dataclass_fields__)
        assert len(fields) == 12
        assert "tool_name" in fields
        assert not any("schema" in f for f in fields)

    def test_no_mcp_import(self):
        import isonome.praxis.dispatch as mod

        with open(mod.__file__, encoding="utf-8") as fh:
            source = fh.read()
        assert "import mcp" not in source
        assert 'from "mcp"' not in source

    def test_dispatch_module_imports_only_stdlib_and_tools(self):
        import ast

        import isonome.praxis.dispatch as mod

        with open(mod.__file__, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots.add(node.module.split(".")[0])
        assert roots <= {"__future__", "collections", "typing", "isonome"}
