"""DEP-068 (P2): the dispatcher reads the declaration — arguments validated.

Exit question: does every one of the 7 default tools reject a missing
``target`` and an extra key, and does a ``params={}`` action that used to run
now fail?

Yes to both, where a declaration exists (a catalog is attached: explicitly on
``execute_batch``/``ToolDispatcher``, or the pillar's own ``tool_catalog``).
"Used to run" is the pre-registered behaviour change: a pillar-wired action on
a default tool name must now carry ``params={"target": ...}``; the bare
``execute_batch(handlers=...)`` call attaches no declaration and is unchanged.

Not in this change: annotations → risk (DEP-064), per-tool grants (DEP-065),
LLM tool slots (DEP-066), ``AWAITING_INPUT`` (DEP-067), per-tool schemas (the
seven defaults share one ``ToolArgs``), no new dependency (the validator is a
150-line reader of the pydantic-emitted subset).
"""

from __future__ import annotations

import time

import pytest

from isonome.praxis import (
    INVALID_ARGS_CODE,
    TOOL_NOT_FOUND_CODE,
    Action,
    ActionOrchestrator,
    InvalidToolArgsError,
    PraxisPillar,
    RetryPolicy,
    ToolAnnotations,
    ToolDispatcher,
    ToolSpec,
    UnknownToolError,
    validate_tool_args,
)
from isonome.praxis.dispatch import IGNORED_SCHEMA_KEYWORDS, SUPPORTED_SCHEMA_KEYWORDS
from isonome.praxis.tools import ToolArgs, ToolCatalog, default_tool_catalog
from isonome.types import AgentIdentity, AgentState

GOOD = {"target": "notes://today"}


@pytest.fixture
def catalog() -> ToolCatalog:
    return default_tool_catalog()


@pytest.fixture
def no_sleep(monkeypatch) -> list[float]:
    calls: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda seconds: calls.append(seconds))
    return calls


def _schema() -> dict:
    """The declared inputSchema of the seven default tools (one shared schema)."""
    return default_tool_catalog().get("fetch").input_schema


# ── the pure validator ───────────────────────────────────────────────────


class TestValidator:
    def test_the_declared_schema_uses_only_supported_keywords(self):
        schema = _schema()
        seen: set[str] = set()

        def walk(node):
            if isinstance(node, dict):
                for key, value in node.items():
                    if key == "properties" and isinstance(value, dict):
                        for sub in value.values():
                            walk(sub)  # names, not keywords
                    else:
                        seen.add(key)
                        walk(value)
            elif isinstance(node, list):
                for item in node:
                    walk(item)

        walk(schema)
        # every keyword in the declared schema is one the validator enforces or
        # one it knowingly ignores: nothing is silently unvalidated
        assert seen <= SUPPORTED_SCHEMA_KEYWORDS | IGNORED_SCHEMA_KEYWORDS
        assert "default" in seen
        assert "minimum" in seen and "maximum" in seen

    def test_valid_arguments_produce_no_errors(self):
        assert validate_tool_args(GOOD, _schema()) == []
        assert validate_tool_args(
            {
                "target": "x",
                "payload": {"any": [1, 2]},
                "timeout_s": 5,
                "dry_run": True,
                "retries": 3,
                "tags": ["a", "b"],
            },
            _schema(),
        ) == []

    def test_empty_params_is_missing_target(self):
        errors = validate_tool_args({}, _schema())
        assert errors == [
            {"loc": ["target"], "msg": "Field required", "type": "missing"}
        ]

    def test_extra_key_is_forbidden(self):
        errors = validate_tool_args({"target": "x", "nonsense": 1}, _schema())
        assert errors == [
            {
                "loc": ["nonsense"],
                "msg": "Extra inputs are not permitted",
                "type": "extra_forbidden",
            }
        ]

    @pytest.mark.parametrize(
        "prop,value",
        [
            ("target", 3),
            ("target", None),
            ("payload", []),
            ("timeout_s", "30"),
            ("dry_run", 1),
            ("retries", "1"),
            ("retries", True),
            ("retries", 1.5),
            ("tags", "a"),
            ("tags", [1]),
            ("tags", ["a", 2]),
        ],
    )
    def test_wrong_type_is_a_type_error(self, prop, value):
        params = {"target": "x"}
        params[prop] = value
        errors = validate_tool_args(params, _schema())
        assert errors, (prop, value)
        assert errors[0]["loc"][0] == prop
        assert errors[0]["type"].startswith("type_error.")

    def test_retries_are_bounded(self):
        assert validate_tool_args({"target": "x", "retries": -1}, _schema())[0][
            "type"
        ] == "greater_than_equal"
        assert validate_tool_args({"target": "x", "retries": 6}, _schema())[0][
            "type"
        ] == "less_than_equal"
        assert validate_tool_args({"target": "x", "retries": 5}, _schema()) == []
        assert validate_tool_args({"target": "x", "retries": 0}, _schema()) == []

    def test_multiple_failures_are_all_reported(self):
        errors = validate_tool_args(
            {"timeout_s": "soon", "retries": 9, "nonsense": 1}, _schema()
        )
        kinds = {(tuple(e["loc"]), e["type"]) for e in errors}
        assert (("target",), "missing") in kinds
        assert (("timeout_s",), "type_error.number") in kinds
        assert (("retries",), "less_than_equal") in kinds
        assert (("nonsense",), "extra_forbidden") in kinds

    def test_payload_is_an_open_object(self):
        assert validate_tool_args(
            {"target": "x", "payload": {"anything": {"deep": [1]}}}, _schema()
        ) == []

    def test_non_object_params(self):
        assert validate_tool_args("target", _schema()) == [
            {"loc": [], "msg": "Input should be a valid object", "type": "type_error.object"}
        ]
        assert validate_tool_args([], _schema())[0]["type"] == "type_error.object"

    @pytest.mark.parametrize(
        "schema,value,kind",
        [
            ({"type": "string", "minLength": 2}, "a", "string_too_short"),
            ({"type": "string", "maxLength": 2}, "abc", "string_too_long"),
            ({"type": "array", "minItems": 2, "items": {"type": "string"}}, ["a"], "too_short"),
            ({"type": "array", "maxItems": 1, "items": {"type": "string"}}, ["a", "b"], "too_long"),
            ({"type": "number", "exclusiveMinimum": 0}, 0, "greater_than"),
            ({"type": "number", "exclusiveMaximum": 1}, 1, "less_than"),
            ({"enum": ["a", "b"]}, "c", "enum"),
            ({"const": "a"}, "b", "const"),
            ({"type": "integer"}, True, "type_error.integer"),
            ({"type": "number"}, False, "type_error.number"),
            ({"type": ["string", "null"]}, 1, "type_error.string"),
        ],
    )
    def test_the_rest_of_the_supported_subset(self, schema, value, kind):
        errors = validate_tool_args(value, schema)
        assert errors[0]["type"] == kind

    def test_unknown_keywords_are_ignored_not_guessed(self):
        # a keyword the validator does not know is not treated as a failure:
        # ``format: uri`` passes any string (no format checking in this scope)
        assert validate_tool_args("not a uri", {"type": "string", "format": "uri"}) == []
        assert validate_tool_args(
            "not a uri", {"type": "string", "format": "uri", "pattern": "^https://"}
        ) == []


# ── the dispatcher ───────────────────────────────────────────────────────


class TestDispatcherValidation:
    def test_invalid_args_error_shape(self, catalog):
        d = ToolDispatcher({"fetch": lambda a: "F"}, catalog=catalog)
        with pytest.raises(InvalidToolArgsError) as info:
            d.dispatch(Action(description="r", tool_name="fetch", params={}))
        exc = info.value
        assert exc.code == INVALID_ARGS_CODE == TOOL_NOT_FOUND_CODE == -32602
        assert exc.kind == "invalid_args"
        assert exc.retryable is False
        assert exc.tool_name == "fetch"
        assert exc.errors == (
            {"loc": ["target"], "msg": "Field required", "type": "missing"},
        )
        wire = exc.to_error()
        assert sorted(wire) == ["code", "data", "message"]
        assert wire["data"]["tool_name"] == "fetch"
        assert wire["data"]["errors"] == [dict(e) for e in exc.errors]
        assert "invalid arguments for tool 'fetch'" in str(exc)

    def test_the_handler_is_not_called_for_invalid_args(self, catalog):
        calls: list[str] = []
        d = ToolDispatcher({"fetch": lambda a: calls.append("x") or "F"}, catalog=catalog)
        with pytest.raises(InvalidToolArgsError):
            d.dispatch(Action(description="r", tool_name="fetch", params={"target": 9}))
        assert calls == []

    def test_a_valid_call_reaches_the_handler(self, catalog):
        seen: list[dict] = []
        d = ToolDispatcher(
            {"fetch": lambda a: seen.append(dict(a.params)) or "F"}, catalog=catalog
        )
        assert d.dispatch(Action(description="r", tool_name="fetch", params=GOOD)) == "F"
        assert seen == [GOOD]

    def test_every_default_tool_rejects_missing_target_and_extra_key(self, catalog):
        for spec in catalog.specs():
            d = ToolDispatcher({spec.name: lambda a: "ok"}, catalog=catalog)
            with pytest.raises(InvalidToolArgsError) as info:
                d.dispatch(
                    Action(description="r", tool_name=spec.name, params={"nonsense": 1})
                )
            types = {e["type"] for e in info.value.errors}
            assert "extra_forbidden" in types
            assert "missing" in types  # target is required on all seven
            assert info.value.tool_name == spec.name
            assert d.dispatch(
                Action(description="r", tool_name=spec.name, params=GOOD)
            ) == "ok"

    def test_unknown_tool_is_still_unknown_not_invalid(self, catalog):
        d = ToolDispatcher({"fetch": lambda a: "F"}, catalog=catalog)
        with pytest.raises(UnknownToolError) as info:
            d.dispatch(
                Action(description="r", tool_name="delete_database", params={})
            )
        assert type(info.value) is UnknownToolError
        assert info.value.kind == "unknown_tool"

    def test_no_catalog_means_no_validation(self):
        d = ToolDispatcher({"fetch": lambda a: "F"})
        assert d.validates_args is False
        assert d.dispatch(Action(description="r", tool_name="fetch", params={})) == "F"
        assert d.dispatch(
            Action(description="r", tool_name="fetch", params={"nonsense": 1})
        ) == "F"

    def test_validate_args_false_disables_validation_with_a_catalog(self, catalog):
        d = ToolDispatcher(
            {"fetch": lambda a: "F"}, catalog=catalog, validate_args=False
        )
        assert d.validates_args is False
        assert d.dispatch(Action(description="r", tool_name="fetch", params={})) == "F"

    def test_a_fallback_name_without_a_declaration_is_not_validated(self, catalog):
        d = ToolDispatcher({}, fallback=lambda a: "fb", catalog=catalog)
        assert d.dispatch(Action(description="r", tool_name="custom", params={})) == "fb"

    def test_validate_is_a_noop_on_valid_params(self, catalog):
        d = ToolDispatcher({"fetch": lambda a: "F"}, catalog=catalog)
        assert d.validate(Action(description="r", tool_name="fetch", params=GOOD)) is None

    def test_custom_catalog_schema_is_the_contract(self):
        spec = ToolSpec(
            name="deploy",
            description="deploy a service",
            input_schema={
                "type": "object",
                "properties": {"service": {"type": "string", "minLength": 3}},
                "required": ["service"],
                "additionalProperties": False,
            },
            annotations=ToolAnnotations(destructive=True),
        )
        cat = ToolCatalog([spec])
        d = ToolDispatcher({"deploy": lambda a: "ok"}, catalog=cat)
        with pytest.raises(InvalidToolArgsError) as info:
            d.dispatch(
                Action(description="d", tool_name="deploy", params={"service": "ab"})
            )
        assert info.value.errors[0]["type"] == "string_too_short"
        assert d.dispatch(
            Action(description="d", tool_name="deploy", params={"service": "api"})
        ) == "ok"

    def test_default_tool_args_model_agrees_with_the_schema(self, catalog):
        # a valid dict accepted by the schema is accepted by the model too
        spec = catalog.get("fetch")
        assert validate_tool_args(GOOD, spec.input_schema) == []
        assert ToolArgs.model_validate(GOOD).target == "notes://today"


# ── the orchestrator ─────────────────────────────────────────────────────


class TestOrchestratorValidation:
    def _orchestrator(self, catalog, actions, seen):
        orch = ActionOrchestrator()
        orch.register_batch(actions)
        report = orch.execute_batch(
            handlers={"fetch": lambda a: seen.append(dict(a.params)) or "ok"},
            catalog=catalog,
        )
        return orch, report

    def test_valid_and_invalid_in_one_batch(self, catalog):
        seen: list[dict] = []
        orch, report = self._orchestrator(
            catalog,
            [
                Action(description="ok", tool_name="fetch", params=GOOD),
                Action(description="bad", tool_name="fetch", params={}),
            ],
            seen,
        )
        assert report.actions_completed == 1
        assert report.actions_failed == 1
        assert report.invalid_args_failures == 1
        assert report.unknown_tool_failures == 0
        assert report.actions_retried == 0
        assert seen == [GOOD]
        bad = next(e for e in orch.execution_log if not e["success"])
        assert bad["error_code"] == -32602
        assert bad["error_type"] == "invalid_args"
        assert bad["attempt"] == 0
        assert "invalid arguments for tool 'fetch'" in bad["error"]

    def test_invalid_args_are_not_retried_and_do_not_sleep(self, catalog, no_sleep):
        seen: list[dict] = []
        orch, report = self._orchestrator(
            catalog,
            [Action(description="bad", tool_name="fetch", params={})],
            seen,
        )
        assert report.actions_failed == 1
        assert report.actions_retried == 0
        assert report.invalid_args_failures == 1
        assert seen == []
        assert no_sleep == []
        result = orch._results[next(iter(orch._actions))][-1]
        assert result.success is False
        assert result.error_code == -32602
        assert result.error_type == "invalid_args"
        assert result.retryable is False
        assert result.attempt == 0

    def test_policy_with_retries_still_does_not_retry(self, catalog, no_sleep):
        orch = ActionOrchestrator()
        orch.register_action(
            Action(
                description="bad",
                tool_name="fetch",
                params={},
                retry_policy=RetryPolicy(max_retries=3, base_delay=7.0),
            )
        )
        report = orch.execute_batch(
            handlers={"fetch": lambda a: "ok"}, catalog=catalog
        )
        assert report.actions_failed == 1
        assert report.actions_retried == 0
        assert no_sleep == []

    def test_without_a_catalog_params_still_pass_through(self):
        seen: list[dict] = []
        orch = ActionOrchestrator()
        orch.register_action(
            Action(description="r", tool_name="fetch", params={"nonsense": 1})
        )
        report = orch.execute_batch(
            handlers={"fetch": lambda a: seen.append(dict(a.params)) or "ok"}
        )
        assert report.actions_completed == 1
        assert report.invalid_args_failures == 0
        assert seen == [{"nonsense": 1}]

    def test_validate_args_false_overrides_a_catalog(self, catalog):
        seen: list[dict] = []
        orch = ActionOrchestrator()
        orch.register_action(Action(description="r", tool_name="fetch", params={}))
        report = orch.execute_batch(
            handlers={"fetch": lambda a: seen.append(dict(a.params)) or "ok"},
            catalog=catalog,
            validate_args=False,
        )
        assert report.actions_completed == 1
        assert report.invalid_args_failures == 0
        assert seen == [{}]

    def test_unknown_tool_and_invalid_args_are_counted_apart(self, catalog):
        orch = ActionOrchestrator()
        orch.register_batch(
            [
                Action(description="u", tool_name="delete_database", params={}),
                Action(description="i", tool_name="fetch", params={}),
                Action(description="ok", tool_name="fetch", params=GOOD),
            ]
        )
        report = orch.execute_batch(
            handlers={"fetch": lambda a: "ok"}, catalog=catalog
        )
        assert report.actions_completed == 1
        assert report.actions_failed == 2
        assert report.unknown_tool_failures == 1
        assert report.invalid_args_failures == 1

    def test_undeclared_handler_with_a_catalog_is_refused(self, catalog):
        orch = ActionOrchestrator()
        orch.register_action(Action(description="r", tool_name="custom", params={}))
        with pytest.raises(ValueError, match="undeclared"):
            orch.execute_batch(handlers={"custom": lambda a: "x"}, catalog=catalog)

    def test_fallback_named_action_skips_validation(self, catalog):
        seen: list[str] = []
        orch = ActionOrchestrator()
        orch.register_batch(
            [
                Action(description="c", tool_name="custom", params={}),
                Action(description="r", tool_name="fetch", params={}),
            ]
        )
        report = orch.execute_batch(
            lambda a: seen.append(a.tool_name) or "fb",
            handlers={"fetch": lambda a: "ok"},
            catalog=catalog,
        )
        assert report.actions_completed == 1
        assert report.actions_failed == 1
        assert seen == ["custom"]


# ── the pillar (the production path) ─────────────────────────────────────


class TestPillarValidation:
    @pytest.fixture
    def state(self) -> AgentState:
        return AgentState(identity=AgentIdentity(name="validation-test"))

    def test_pillar_validates_against_its_default_catalog(self, state):
        seen: list[dict] = []
        pillar = PraxisPillar(
            name="p",
            handlers={"fetch": lambda a: seen.append(dict(a.params)) or "F"},
        )
        pillar.initialize(state)
        pillar.orchestrator.register_action(
            Action(description="r", tool_name="fetch", params={})
        )
        report = pillar.execute_pending()
        assert report is not None
        assert report.actions_failed == 1
        assert report.invalid_args_failures == 1
        assert seen == []
        assert report.unknown_tool_failures == 0

    def test_pillar_valid_params_run(self, state):
        pillar = PraxisPillar(name="p", handlers={"fetch": lambda a: "F"})
        pillar.initialize(state)
        pillar.orchestrator.register_action(
            Action(description="r", tool_name="fetch", params=GOOD)
        )
        report = pillar.execute_pending()
        assert report is not None
        assert report.actions_completed == 1
        assert report.invalid_args_failures == 0

    def test_pillar_validate_args_false_restores_untyped_params(self, state):
        seen: list[dict] = []
        pillar = PraxisPillar(
            name="p",
            handlers={"fetch": lambda a: seen.append(dict(a.params)) or "F"},
            validate_args=False,
        )
        pillar.initialize(state)
        pillar.orchestrator.register_action(
            Action(description="r", tool_name="fetch", params={})
        )
        report = pillar.execute_pending()
        assert report is not None
        assert report.actions_completed == 1
        assert seen == [{}]

    def test_pillar_with_a_custom_catalog_validates_that_schema(self, state):
        spec = ToolSpec(
            name="sum",
            description="add numbers",
            input_schema={
                "type": "object",
                "properties": {"n": {"type": "integer", "minimum": 1}},
                "required": ["n"],
                "additionalProperties": False,
            },
        )
        cat = ToolCatalog([spec])
        pillar = PraxisPillar(
            name="p",
            handlers={"sum": lambda a: a.params.get("n", 0) + 1},
            tool_catalog=cat,
        )
        pillar.initialize(state)
        pillar.orchestrator.register_batch(
            [
                Action(description="ok", tool_name="sum", params={"n": 2}),
                Action(description="bad", tool_name="sum", params={"n": 0}),
            ]
        )
        report = pillar.execute_pending()
        assert report is not None
        assert report.actions_completed == 1
        assert report.invalid_args_failures == 1

    def test_pillar_tools_list_is_unchanged(self):
        assert len(PraxisPillar(name="p").tools_list()) == 7


class TestScopeBoundary:
    def test_no_new_dependency(self):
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

    def test_action_is_still_twelve_fields(self):
        assert len(Action.__dataclass_fields__) == 12

    def test_annotations_are_still_not_read_for_risk(self):
        # DEP-064 is the next seam: risk is the planner's, not the annotation's
        action = Action(description="delete the database", tool_name="execute")
        assert action.risk.value == 1  # LOW, not CRITICAL
