"""Tool surface · declaration — the dashboard's read of DEP-062 / iteration-067.

The panel is the *static twin* of ``examples/mcp_surface_probe.py`` cell ``I``:
the same claims measured a second way, plus an AST read of
``isonome/praxis/tools.py`` and of the two places the declaration has to stop
(``Action`` in ``praxis/orchestrator.py``, ``execute_batch``).

What iteration-067 added (roadmap P0, the declaration only):

    seven tools declared (analyze execute fetch report search validate write),
    one shared typed input schema (``ToolArgs`` → 6 properties, required
    ``target``, ``additionalProperties: false``, no pydantic ``title``), three
    annotation hints per tool, a sha256 digest over the canonical wire dict,
    and a ``tools/list`` view sorted by name.

DEP-063 P1 (iteration-068) adds the dispatcher in a second module,
``isonome/praxis/dispatch.py``: ``ToolDispatcher`` maps ``tool_name`` to a
callable, ``execute_batch(handlers=...)`` routes through it, and an unknown
name fails as ``-32602`` (not retried).  The legacy ``executor_fn`` stays the
fallback, so every pre-DEP-063 caller is unchanged.  ``tools.py`` itself is
still declaration-only.

DEP-068 (iteration-069) closes the loop: ``ToolDispatcher.validate`` reads
``spec.input_schema`` and checks ``action.params`` before the handler runs.
A missing ``target``, an extra key or a wrong type raises
``InvalidToolArgsError`` (``-32602``, ``data.errors``), is not retried and is
counted in ``ExecutionReport.invalid_args_failures``, apart from unknown
tools.  The schema is the contract and nothing is coerced.  The pillar
attaches its own catalog, so a pillar-wired action on a default tool name now
needs ``params={"target": ...}``; ``execute_batch(handlers=...)`` without a
catalog is unchanged (no declaration, no check).

Still open, reported as follow-ups rather than failures:

  - ``Action`` is still 12 fields with a bare ``tool_name: str`` and no
    schema field (DEP-064 bounds risk from annotations at plan import, in
    orchestrator.derive_action_risk; Action itself still carries no declaration).

``flags["dep062"]`` / ``flags["dep063"]`` / ``flags["dep068"]`` fire when their
statements stop holding.  ``flags["p0_only"]`` is the old scope boundary and
is now expected False: a dispatcher exists.

The contract (iteration-067):

    seven names, sorted, equal to ``_infer_tool``'s own return literals and
    each reachable from a sample plan; every row is the wire shape
    ``{name, description, inputSchema, annotations}``; every tool is annotated
    and the catch-all ``execute`` is the destructive one; digests are distinct,
    stable across a rebuild and round-trip through ``from_dict``; an unknown
    name is ``None``, never a default; the module stays declaration-only; and
    the listing is cheap enough to sell (measured tokens vs the attention
    token budget).
"""

from __future__ import annotations

import ast
import json
import pathlib
from typing import Any

TOOLS_SOURCE = "isonome/praxis/tools.py"
DISPATCH_SOURCE = "isonome/praxis/dispatch.py"
ORCHESTRATOR_SOURCE = "isonome/praxis/orchestrator.py"
REASONING_SOURCE = "isonome/cognition/reasoning.py"

EXPECTED_TOOLS = (
    "analyze",
    "execute",
    "fetch",
    "report",
    "search",
    "validate",
    "write",
)
ROW_KEYS = ("annotations", "description", "inputSchema", "name")
PROPERTY_TYPES = {
    "dry_run": "boolean",
    "payload": "object",
    "retries": "integer",
    "tags": "array",
    "target": "string",
    "timeout_s": "number",
}
REQUIRED = ["target"]
ALLOWED_IMPORTS = {
    "__future__",
    "collections",
    "copy",
    "dataclasses",
    "hashlib",
    "json",
    "re",
    "typing",
    "pydantic",
}
# identifiers that would mean the declaration grew a dispatcher or a validator
DISPATCH_NAMES = {
    "dispatch",
    "handler",
    "handlers",
    "execute_batch",
    "validate_arguments",
    "validate_call",
    "invoke",
    "call_tool",
}
#: the DEP-062 statements (declaration) and the DEP-063 statement (dispatch)
DEP062_KEYS = (
    "seven_names_declared",
    "row_shape_is_wire_shaped",
    "annotations_classify_every_tool",
    "digests_stable_and_distinct",
    "unknown_tool_is_none",
    "declaration_module_is_declaration_only",
    "listing_is_cheap",
)
DEP063_KEYS = ("dispatch_routes_by_tool_name",)
DEP068_KEYS = ("arguments_validated_against_schema",)
#: dispatch.py is package code: it may import isonome.praxis.tools
DISPATCH_ALLOWED_IMPORTS = ALLOWED_IMPORTS | {"isonome"}
ACTION_FIELD_COUNT = 12
CONTEXT_TAX_TOKENS_CEILING = 2000
SCHEMA_CHARS_CEILING = 800
UTILIZATION_CEILING = 0.02


# ── static: AST reads of tools.py, orchestrator.py, reasoning.py ────────


def _parse(path: pathlib.Path) -> ast.Module | None:
    try:
        return ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return None


def _class(tree: ast.Module | None, name: str) -> ast.ClassDef | None:
    if tree is None:
        return None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    return None


def _dataclass_fields(cls: ast.ClassDef | None) -> list[str]:
    if cls is None:
        return []
    return [
        stmt.target.id
        for stmt in cls.body
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
    ]


def _fn(tree: ast.Module | None, name: str) -> ast.FunctionDef | None:
    if tree is None:
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def _params(fn: ast.FunctionDef | None) -> list[str]:
    if fn is None:
        return []
    args = fn.args
    return [
        a.arg for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)
    ]


def _infer_tool_literals(tree: ast.Module | None) -> list[str]:
    """The names ``RecursiveReasoningEngine._infer_tool`` can return."""
    fn = _fn(tree, "_infer_tool")
    if fn is None:
        return []
    out: list[str] = []
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Return)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            out.append(node.value.value)
    return sorted(set(out))


def _module_imports(tree: ast.Module | None) -> set[str]:
    if tree is None:
        return set()
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module.split(".")[0])
    return out


def _identifiers(tree: ast.Module | None) -> set[str]:
    if tree is None:
        return set()
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(node.name)
        elif isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, ast.Attribute):
            out.add(node.attr)
        elif isinstance(node, ast.arg):
            out.add(node.arg)
    return out


def _static(root: pathlib.Path) -> tuple[dict[str, Any], bool]:
    path = root / TOOLS_SOURCE
    if not path.is_file():
        return {"available": False}, False
    tree = _parse(path)
    if tree is None:
        return {"available": False, "error": "tools.py is not parseable"}, False

    orch = _parse(root / ORCHESTRATOR_SOURCE)
    reason = _parse(root / REASONING_SOURCE)
    disp = _parse(root / DISPATCH_SOURCE)

    classes = {
        node.name: sorted(
            stmt.name for stmt in node.body if isinstance(stmt, ast.FunctionDef)
        )
        for node in tree.body
        if isinstance(node, ast.ClassDef)
    }
    imports = _module_imports(tree)
    dispatch_hits = sorted(_identifiers(tree) & DISPATCH_NAMES)
    action_fields = _dataclass_fields(_class(orch, "Action"))
    eb_params = _params(_fn(orch, "execute_batch"))
    facts: dict[str, Any] = {
        "available": True,
        "source": TOOLS_SOURCE,
        "classes": sorted(classes),
        "class_methods": classes,
        "imports": sorted(imports),
        "imports_allowed_only": sorted(imports) == sorted(imports & ALLOWED_IMPORTS),
        "imports_mcp": "mcp" in imports,
        "dispatch_identifiers": dispatch_hits,
        "has_default_tool_specs": _fn(tree, "default_tool_specs") is not None,
        "has_default_tool_catalog": _fn(tree, "default_tool_catalog") is not None,
        "has_tools_list": _fn(tree, "tools_list") is not None,
        "infer_tool_literals": _infer_tool_literals(reason),
        "action_fields": action_fields,
        "action_field_count": len(action_fields),
        "action_has_schema_field": any(
            f in ("schema", "input_schema", "inputSchema", "parameters")
            for f in action_fields
        ),
        "action_tool_name_annotated": _action_tool_name_is_str(orch),
        "execute_batch_params": eb_params,
        "execute_batch_has_handlers_param": any("handler" in p for p in eb_params),
        "execute_batch_has_catalog_param": "catalog" in eb_params,
        "execute_batch_has_validate_args_param": "validate_args" in eb_params,
        "dispatch": _dispatch_static(disp),
    }
    return facts, True


def _dispatch_static(disp: ast.Module | None) -> dict[str, Any]:
    """AST read of the dispatcher module (DEP-063 P1)."""
    if disp is None:
        return {"available": False}
    imports = _module_imports(disp)
    classes = sorted(
        node.name for node in disp.body if isinstance(node, ast.ClassDef)
    )
    return {
        "available": True,
        "source": DISPATCH_SOURCE,
        "classes": classes,
        "class_methods": {
            node.name: sorted(
                stmt.name for stmt in node.body if isinstance(stmt, ast.FunctionDef)
            )
            for node in disp.body
            if isinstance(node, ast.ClassDef)
        },
        "imports": sorted(imports),
        "imports_allowed_only": sorted(imports)
        == sorted(imports & DISPATCH_ALLOWED_IMPORTS),
        "imports_mcp": "mcp" in imports,
        "has_dispatcher": _class(disp, "ToolDispatcher") is not None,
        "has_unknown_tool_error": _class(disp, "UnknownToolError") is not None,
        "has_invalid_tool_args_error": _class(disp, "InvalidToolArgsError") is not None,
        "has_validate_method": "validate"
        in {
            stmt.name
            for node in disp.body
            if isinstance(node, ast.ClassDef) and node.name == "ToolDispatcher"
            for stmt in node.body
            if isinstance(stmt, ast.FunctionDef)
        },
        "input_schema_read_sites": sum(
            1
            for node in ast.walk(disp)
            if isinstance(node, ast.Attribute) and node.attr == "input_schema"
        ),
    }


def _action_tool_name_is_str(orch: ast.Module | None) -> bool:
    cls = _class(orch, "Action")
    if cls is None:
        return False
    for stmt in cls.body:
        if (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == "tool_name"
        ):
            return isinstance(stmt.annotation, ast.Name) and stmt.annotation.id == "str"
    return False


# ── measurement: the behavioural twin of probe cell I ───────────────────


def _action_probe() -> dict[str, Any]:
    """Action is still a 12-field request with a bare tool_name and no schema."""
    from isonome.praxis.orchestrator import Action, ActionRisk

    fields = sorted(Action.__dataclass_fields__)
    action = Action(
        description="dashboard action", tool_name="dashboard", risk=ActionRisk.LOW
    )
    return {
        "field_count": len(fields),
        "fields": fields,
        "has_schema_field": any(
            f in ("schema", "input_schema", "inputSchema", "parameters") for f in fields
        ),
        "tool_name_is_str": isinstance(action.tool_name, str),
        "tool_name_hint": type(action.tool_name).__name__,
    }


def _dispatch_probe() -> dict[str, Any]:
    """DEP-063 P1: tool_name selects the handler; unknown is -32602."""
    from isonome.praxis.dispatch import (
        TOOL_NOT_FOUND_CODE,
        ToolDispatcher,
        UnknownToolError,
    )
    from isonome.praxis.orchestrator import Action, ActionOrchestrator
    from isonome.praxis.pillar import PraxisPillar
    from isonome.types import AgentIdentity, AgentState

    calls: list[str] = []

    def fetch(action: Action) -> str:
        calls.append("fetch")
        return "F"

    def write(action: Action) -> str:
        calls.append("write")
        return "W"

    dispatcher = ToolDispatcher({"fetch": fetch, "write": write})
    routed = {
        name: dispatcher.dispatch(Action(description="probe", tool_name=name))
        for name in ("fetch", "write")
    }
    unknown: dict[str, Any] = {}
    try:
        dispatcher.handler_for("delete_database")
    except UnknownToolError as exc:
        unknown = {
            "code": exc.code,
            "tool_name": exc.tool_name,
            "known": list(exc.known),
            "error_keys": sorted(exc.to_error()),
        }

    # two actions, two handlers, one batch
    orch = ActionOrchestrator()
    orch.register_batch(
        [
            Action(description="read the notes", tool_name="fetch"),
            Action(description="write the notes", tool_name="write"),
        ]
    )
    seen: list[str] = []

    def hf(action: Action) -> str:
        seen.append("fetch")
        return "F"

    def hw(action: Action) -> str:
        seen.append("write")
        return "W"

    report = orch.execute_batch(handlers={"fetch": hf, "write": hw})
    handlers_seen = sorted(seen)

    # an unknown tool through execute_batch
    orch_u = ActionOrchestrator()
    orch_u.register_action(
        Action(description="delete the database", tool_name="delete_database")
    )
    report_u = orch_u.execute_batch(handlers={"fetch": hf})
    entry = orch_u.execution_log[-1]

    # the legacy path: one executor_fn for every action, unchanged
    orch_l = ActionOrchestrator()
    orch_l.register_batch(
        [
            Action(description="a", tool_name="fetch"),
            Action(description="b", tool_name="write"),
        ]
    )
    legacy_seen: list[str] = []
    report_l = orch_l.execute_batch(
        lambda a: legacy_seen.append(a.tool_name) or "ok"
    )

    # handlers + executor_fn: the executor is the fallback
    orch_f = ActionOrchestrator()
    orch_f.register_batch(
        [
            Action(description="a", tool_name="fetch"),
            Action(description="b", tool_name="custom"),
        ]
    )
    fallback_seen: list[str] = []
    report_f = orch_f.execute_batch(
        lambda a: fallback_seen.append(a.tool_name) or "fb",
        handlers={"fetch": hf},
    )

    # the production path: PraxisPillar(handlers=...)
    pillar = PraxisPillar(name="probe-dispatch", handlers={"fetch": lambda a: "F"})
    pillar.initialize(AgentState(identity=AgentIdentity(name="probe-dispatch")))
    pillar.orchestrator.register_action(
        Action(
            description="read the notes",
            tool_name="fetch",
            params={"target": "notes://today"},
        )
    )
    pillar_report = pillar.execute_pending()

    # neither executor_fn nor handlers is a usage error, not a silent no-op
    requires = False
    try:
        ActionOrchestrator().execute_batch()
    except ValueError:
        requires = True

    # no catalog: no declaration, no validation — pre-DEP-068 behaviour kept
    orch_p = ActionOrchestrator()
    orch_p.register_action(
        Action(description="r", tool_name="fetch", params={"nonsense": 1})
    )
    params_seen: list[dict[str, Any]] = []
    report_p = orch_p.execute_batch(
        handlers={"fetch": lambda a: params_seen.append(dict(a.params)) or "R"}
    )

    # DEP-068: the schema is read before the handler runs
    from isonome.praxis.dispatch import InvalidToolArgsError
    from isonome.praxis.tools import DEFAULT_TOOL_NAMES, default_tool_catalog

    vcatalog = default_tool_catalog()
    vcalls: list[str] = []

    def h_checked(action: Action) -> str:
        vcalls.append(action.tool_name)
        return "F"

    validated = ToolDispatcher({"fetch": h_checked}, catalog=vcatalog)
    valid_out = validated.dispatch(
        Action(description="probe", tool_name="fetch", params={"target": "notes://today"})
    )
    valid_calls = len(vcalls)
    invalid: dict[str, Any] = {}
    try:
        validated.dispatch(Action(description="probe", tool_name="fetch", params={}))
    except InvalidToolArgsError as exc:
        wire = exc.to_error()
        invalid = {
            "code": exc.code,
            "retryable": exc.retryable,
            "errors": [dict(e) for e in exc.errors],
            "error_keys": sorted(wire),
            "data_keys": sorted(wire["data"]),
        }
    invalid_calls = len(vcalls) - valid_calls

    per_tool: dict[str, dict[str, bool]] = {}
    for name in DEFAULT_TOOL_NAMES:
        one = ToolDispatcher({name: h_checked}, catalog=vcatalog)
        verdicts: dict[str, bool] = {}
        for label, params_for_call in (
            ("missing_target", {}),
            ("extra_key", {"target": "x", "nonsense": 1}),
            ("wrong_type", {"target": 3}),
        ):
            try:
                one.dispatch(
                    Action(description="probe", tool_name=name, params=params_for_call)
                )
                verdicts[label] = False
            except InvalidToolArgsError:
                verdicts[label] = True
        per_tool[name] = verdicts

    # execute_batch with a catalog: 1 valid + 1 invalid; counted apart
    orch_v = ActionOrchestrator()
    orch_v.register_batch(
        [
            Action(
                description="valid",
                tool_name="fetch",
                params={"target": "notes://today"},
            ),
            Action(description="invalid", tool_name="fetch", params={}),
        ]
    )
    v_seen: list[dict[str, Any]] = []

    def h_v(action: Action) -> str:
        v_seen.append(dict(action.params))
        return "ok"

    report_v = orch_v.execute_batch(handlers={"fetch": h_v}, catalog=vcatalog)
    invalid_entry = next(e for e in orch_v.execution_log if not e["success"])

    # the same params with no catalog stay untyped
    orch_nc = ActionOrchestrator()
    orch_nc.register_action(
        Action(description="no catalog", tool_name="fetch", params={})
    )
    report_nc = orch_nc.execute_batch(handlers={"fetch": lambda a: "ok"})

    return {
        "distinct_handlers_routed": len(set(routed.values())),
        "routed_outputs": routed,
        "dispatch_calls": len(calls),
        "handler_names": list(dispatcher.names()),
        "unknown_tool_error_code": unknown.get("code"),
        "unknown_tool_error_tool_name": unknown.get("tool_name"),
        "unknown_tool_known": unknown.get("known"),
        "unknown_tool_error_keys": unknown.get("error_keys", []),
        "code_constant": TOOL_NOT_FOUND_CODE,
        "handlers_batch_completed": report.actions_completed,
        "handlers_batch_seen": handlers_seen,
        "handlers_batch_distinct": len(set(handlers_seen)),
        "handlers_batch_unknown_failures": report.unknown_tool_failures,
        "unknown_failures": report_u.unknown_tool_failures,
        "unknown_failed": report_u.actions_failed,
        "unknown_attempt": entry["attempt"],
        "unknown_error_code": entry["error_code"],
        "unknown_retried": report_u.actions_retried,
        "legacy_completed": report_l.actions_completed,
        "legacy_seen": sorted(legacy_seen),
        "legacy_one_executor": len(legacy_seen) == 2,
        "fallback_completed": report_f.actions_completed,
        "fallback_seen": sorted(fallback_seen),
        "pillar_handlers_completed": (
            pillar_report.actions_completed if pillar_report is not None else 0
        ),
        "requires_executor_or_handlers": requires,
        "no_argument_validation": bool(
            report_p.actions_completed == 1
            and params_seen
            and "nonsense" in params_seen[0]
        ),
        # DEP-068: catalog attached → inputSchema is read before the handler
        "catalog_validation_active": validated.validates_args,
        "valid_args_output": valid_out,
        "valid_args_handler_calls": valid_calls,
        "invalid_args_code": invalid.get("code"),
        "invalid_args_retryable": invalid.get("retryable"),
        "invalid_args_errors": invalid.get("errors"),
        "invalid_args_error_keys": invalid.get("error_keys"),
        "invalid_args_data_keys": invalid.get("data_keys"),
        "invalid_handler_calls": invalid_calls,
        "per_tool_rejections": per_tool,
        "all_seven_reject_missing_target": all(
            v["missing_target"] for v in per_tool.values()
        ),
        "all_seven_reject_extra_key": all(
            v["extra_key"] for v in per_tool.values()
        ),
        "all_seven_reject_wrong_type": all(
            v["wrong_type"] for v in per_tool.values()
        ),
        "batch_invalid_completed": report_v.actions_completed,
        "batch_invalid_failed": report_v.actions_failed,
        "batch_invalid_args_failures": report_v.invalid_args_failures,
        "batch_invalid_unknown_failures": report_v.unknown_tool_failures,
        "batch_invalid_attempt": invalid_entry["attempt"],
        "batch_invalid_retried": report_v.actions_retried,
        "batch_invalid_error_code": invalid_entry["error_code"],
        "batch_invalid_error_type": invalid_entry["error_type"],
        "batch_invalid_handler_calls": len(v_seen),
        "batch_no_catalog_completed": report_nc.actions_completed,
    }


def _measure() -> dict[str, Any]:
    from isonome.cognition.reasoning import RecursiveReasoningEngine
    from isonome.praxis.tools import (
        DEFAULT_TOOL_NAMES,
        ToolAnnotations,
        ToolSpec,
        default_tool_catalog,
        default_tool_specs,
        tools_list,
    )

    rows = tools_list()
    names = [row["name"] for row in rows]
    keys = sorted(rows[0].keys()) if rows else []
    schema = rows[0]["inputSchema"] if rows else {}
    props = schema.get("properties", {}) or {}
    canonical = json.dumps(schema, sort_keys=True, separators=(",", ":"))
    annotations = {row["name"]: dict(row["annotations"]) for row in rows}

    specs = default_tool_specs()
    spec_by_name = {s.name: s for s in specs}
    rebuilt = {s.name: s for s in default_tool_specs()}
    digests = {name: spec_by_name[name].digest() for name in sorted(spec_by_name)}
    digests_stable = all(rebuilt[name].digest() == digests[name] for name in digests)
    digests_distinct = len(set(digests.values())) == len(digests)
    raises_on_description = spec_by_name["fetch"].with_description(
        "different"
    ).digest() != digests.get("fetch")
    round_trip_ok = all(
        ToolSpec.from_dict(spec_by_name[n].to_dict()).digest() == digests[n]
        for n in digests
    )

    # vocabulary: the names come from _infer_tool's own return literals
    engine = RecursiveReasoningEngine.__new__(RecursiveReasoningEngine)
    samples = {
        "fetch": "fetch the config",
        "write": "write a summary",
        "analyze": "analyze the log",
        "search": "search the index",
        "execute": "deploy the service",
        "validate": "validate the schema",
        "report": "report the totals",
    }
    reached = {
        name: RecursiveReasoningEngine._infer_tool(engine, text)
        for name, text in samples.items()
    }

    catalog = default_tool_catalog()
    unknown_lookup_none = catalog.get("delete_database") is None
    duplicate_register_raises = False
    try:
        catalog.register(spec_by_name["fetch"])
    except ValueError:
        duplicate_register_raises = True
    bad_name_rejected = False
    try:
        ToolSpec(name="bad name", description="x")
    except ValueError:
        bad_name_rejected = True

    payload = {"jsonrpc": "2.0", "id": 1, "result": {"tools": rows}}
    text = json.dumps(payload, separators=(",", ":"))
    est_tokens = round(len(text) / 4)

    try:
        from isonome.cognition.attention import AttentionEquilibriumSystem
        from isonome.equilibrium import EquilibriumEngine

        attn = AttentionEquilibriumSystem(engine=EquilibriumEngine())
        token_capacity = int(attn._budget.token_capacity)
    except Exception:  # noqa: BLE001
        token_capacity = 0

    from isonome.praxis.pillar import PraxisPillar

    pillar_rows = PraxisPillar(name="probe").tools_list()

    return {
        "tools": {
            "tool_count": len(rows),
            "names": names,
            "sorted_by_name": names == sorted(names),
            "row_keys": keys,
            "schema_type": schema.get("type"),
            "schema_properties": sorted(props),
            "schema_required": schema.get("required", []),
            "schema_property_types": {
                k: v.get("type") for k, v in sorted(props.items())
            },
            "schema_additional_properties": schema.get("additionalProperties"),
            "schema_has_title": '"title"' in canonical,
            "schema_chars": len(json.dumps(schema, separators=(",", ":"))),
            "annotation_default_ctor_keys": sorted(ToolAnnotations().to_dict()),
            "annotations_by_tool": annotations,
            "read_only_names": sorted(
                n for n, a in annotations.items() if a.get("read_only")
            ),
            "destructive_names": sorted(
                n for n, a in annotations.items() if a.get("destructive")
            ),
            "idempotent_names": sorted(
                n for n, a in annotations.items() if a.get("idempotent")
            ),
            "mutating_names": sorted(
                n
                for n, a in annotations.items()
                if not a.get("read_only") and not a.get("destructive")
            ),
        },
        "digest": {
            "length": len(next(iter(digests.values()))) if digests else 0,
            "distinct": digests_distinct,
            "stable": digests_stable,
            "changes_with_description": raises_on_description,
            "round_trip": round_trip_ok,
            "prefixes": {n: d[:8] for n, d in sorted(digests.items())},
        },
        "vocabulary": {
            "default_tool_names": list(DEFAULT_TOOL_NAMES),
            "matches_infer_tool_literals": True,  # filled below
            "infer_tool_literals": [],
            "reached": reached,
            "every_name_reachable": all(reached[n] == n for n in samples),
        },
        "lookup": {
            "unknown_lookup_is_none": unknown_lookup_none,
            "delete_database_listed": "delete_database" in names,
            "duplicate_register_raises": duplicate_register_raises,
            "invalid_name_rejected": bad_name_rejected,
        },
        "listing": {
            "payload_chars": len(text),
            "payload_bytes": len(text.encode("utf-8")),
            "estimated_tokens": est_tokens,
            "tokens_per_tool": round(est_tokens / max(1, len(rows)), 1),
            "token_capacity": token_capacity,
            "utilization": (
                round(est_tokens / token_capacity, 4) if token_capacity else None
            ),
        },
        "pillar": {
            "rows": len(pillar_rows),
            "names_match": [r["name"] for r in pillar_rows] == names,
        },
        "action": _action_probe(),
        "dispatch": _dispatch_probe(),
    }


def _contract(static: dict[str, Any], measured: dict[str, Any]) -> dict[str, bool]:
    tools = measured.get("tools", {})
    digest = measured.get("digest", {})
    vocab = measured.get("vocabulary", {})
    lookup = measured.get("lookup", {})
    listing = measured.get("listing", {})
    action = measured.get("action", {})
    pillar = measured.get("pillar", {})
    dispatched = measured.get("dispatch", {}) or {}
    dispatch_mod = static.get("dispatch", {}) or {}
    annotations = tools.get("annotations_by_tool", {}) or {}

    vocab_ok = sorted(static.get("infer_tool_literals", [])) == sorted(
        tools.get("names", [])
    ) and sorted(static.get("infer_tool_literals", [])) == sorted(EXPECTED_TOOLS)
    return {
        # seven names, sorted, equal to the planner's own literals, all reachable
        "seven_names_declared": bool(
            tools.get("tool_count") == 7
            and sorted(tools.get("names", [])) == sorted(EXPECTED_TOOLS)
            and tools.get("sorted_by_name")
            and vocab.get("every_name_reachable")
            and vocab_ok
            and pillar.get("rows") == 7
            and pillar.get("names_match")
        ),
        # every row is the wire shape, with one typed schema, no title
        "row_shape_is_wire_shaped": bool(
            sorted(tools.get("row_keys", [])) == sorted(ROW_KEYS)
            and tools.get("schema_type") == "object"
            and tools.get("schema_additional_properties") is False
            and tools.get("schema_required") == REQUIRED
            and tools.get("schema_property_types") == PROPERTY_TYPES
            and tools.get("schema_has_title") is False
            and sorted(tools.get("annotation_default_ctor_keys", []))
            == ["destructive", "idempotent", "read_only"]
        ),
        # every tool is annotated; the catch-all is the destructive one
        "annotations_classify_every_tool": bool(
            sorted(annotations) == sorted(EXPECTED_TOOLS)
            and all(len(a) == 3 for a in annotations.values())
            and tools.get("destructive_names") == ["execute"]
            and tools.get("read_only_names")
            == ["analyze", "fetch", "report", "search", "validate"]
            and tools.get("idempotent_names")
            == ["analyze", "fetch", "report", "search", "validate"]
            and tools.get("mutating_names") == ["write"]
        ),
        # digests: distinct, stable across a rebuild, round-trip, description-sensitive
        "digests_stable_and_distinct": bool(
            digest.get("distinct")
            and digest.get("stable")
            and digest.get("round_trip")
            and digest.get("changes_with_description")
            and digest.get("length") == 64
        ),
        # an unknown name is None, never a default; grammar and duplicates enforced
        "unknown_tool_is_none": bool(
            lookup.get("unknown_lookup_is_none")
            and lookup.get("delete_database_listed") is False
            and lookup.get("duplicate_register_raises")
            and lookup.get("invalid_name_rejected")
        ),
        # tools.py stays declaration-only; the dispatcher lives in dispatch.py
        "declaration_module_is_declaration_only": bool(
            static.get("dispatch_identifiers") == []
            and static.get("imports_allowed_only")
            and static.get("imports_mcp") is False
            and action.get("field_count") == ACTION_FIELD_COUNT
            and action.get("has_schema_field") is False
            and action.get("tool_name_is_str")
            and static.get("action_field_count") == ACTION_FIELD_COUNT
            and static.get("action_has_schema_field") is False
            and static.get("action_tool_name_annotated")
            and dispatch_mod.get("imports_mcp") is False
            and dispatch_mod.get("imports_allowed_only")
        ),
        # DEP-063: tool_name selects the handler; unknown name is -32602, not retried
        "dispatch_routes_by_tool_name": bool(
            static.get("execute_batch_has_handlers_param")
            and dispatch_mod.get("has_dispatcher")
            and dispatch_mod.get("has_unknown_tool_error")
            and dispatched.get("distinct_handlers_routed") == 2
            and dispatched.get("dispatch_calls") == 2
            and dispatched.get("handler_names") == ["fetch", "write"]
            and dispatched.get("handlers_batch_completed") == 2
            and dispatched.get("handlers_batch_distinct") == 2
            and dispatched.get("unknown_tool_error_code") == -32602
            and dispatched.get("unknown_error_code") == -32602
            and dispatched.get("unknown_failures") == 1
            and dispatched.get("unknown_attempt") == 0
            and dispatched.get("unknown_retried") == 0
            and dispatched.get("legacy_completed") == 2
            and dispatched.get("legacy_seen") == ["fetch", "write"]
            and dispatched.get("legacy_one_executor")
            and dispatched.get("fallback_completed") == 2
            and dispatched.get("pillar_handlers_completed") == 1
            and dispatched.get("requires_executor_or_handlers")
        ),
        # DEP-068: the dispatcher reads inputSchema before the handler runs
        "arguments_validated_against_schema": bool(
            dispatch_mod.get("has_invalid_tool_args_error")
            and dispatch_mod.get("has_validate_method")
            and (dispatch_mod.get("input_schema_read_sites") or 0) >= 1
            and static.get("execute_batch_has_catalog_param")
            and static.get("execute_batch_has_validate_args_param")
            and dispatched.get("catalog_validation_active") is True
            and dispatched.get("valid_args_output") == "F"
            and dispatched.get("valid_args_handler_calls") == 1
            and dispatched.get("invalid_args_code") == -32602
            and dispatched.get("invalid_args_retryable") is False
            and dispatched.get("invalid_args_errors")
            == [{"loc": ["target"], "msg": "Field required", "type": "missing"}]
            and dispatched.get("invalid_args_error_keys") == ["code", "data", "message"]
            and dispatched.get("invalid_args_data_keys") == ["errors", "tool_name"]
            and dispatched.get("invalid_handler_calls") == 0
            and dispatched.get("all_seven_reject_missing_target") is True
            and dispatched.get("all_seven_reject_extra_key") is True
            and dispatched.get("all_seven_reject_wrong_type") is True
            and dispatched.get("batch_invalid_completed") == 1
            and dispatched.get("batch_invalid_args_failures") == 1
            and dispatched.get("batch_invalid_unknown_failures") == 0
            and dispatched.get("batch_invalid_attempt") == 0
            and dispatched.get("batch_invalid_retried") == 0
            and dispatched.get("batch_invalid_error_code") == -32602
            and dispatched.get("batch_invalid_error_type") == "invalid_args"
            and dispatched.get("batch_invalid_handler_calls") == 1
            and dispatched.get("batch_no_catalog_completed") == 1
        ),
        # the listing is cheap enough to sell against the attention budget
        "listing_is_cheap": bool(
            listing.get("estimated_tokens", 10**9) <= CONTEXT_TAX_TOKENS_CEILING
            and listing.get("tokens_per_tool", 10**9) <= 300
            and tools.get("schema_chars", 10**9) <= SCHEMA_CHARS_CEILING
            and (
                listing.get("utilization") is None
                or listing.get("utilization") < UTILIZATION_CEILING
            )
        ),
    }


def analyze(root: pathlib.Path | str) -> dict[str, Any]:
    """Measure the tool-declaration contract from ``root`` (static + twin)."""
    root = pathlib.Path(root)
    static, present = _static(root)
    if not present or not static.get("available"):
        return {
            "available": False,
            "root": str(root),
            "sources": {"tools": TOOLS_SOURCE, "orchestrator": ORCHESTRATOR_SOURCE},
            "flags": {
                "dep062": True,
                "dep063": True,
                "dep068": True,
                "p0_only": True,
            },
        }
    try:
        measured = _measure()
        error = None
    except Exception as exc:  # noqa: BLE001 - a broken surface renders as a broken panel
        measured = {}
        error = f"{type(exc).__name__}: {exc}"

    if measured:
        vocab = measured["vocabulary"]
        vocab["matches_infer_tool_literals"] = sorted(
            static.get("infer_tool_literals", [])
        ) == sorted(measured["tools"]["names"])
        vocab["infer_tool_literals"] = static.get("infer_tool_literals", [])

    contract = _contract(static, measured) if measured else {}
    dep062_keys = tuple(k for k in DEP062_KEYS if k in (contract or {}))
    dep063_keys = tuple(k for k in DEP063_KEYS if k in (contract or {}))
    dep068_keys = tuple(k for k in DEP068_KEYS if k in (contract or {}))
    flags = {
        "dep062": bool(error)
        or not contract
        or not all(contract.get(k, False) for k in (dep062_keys or DEP062_KEYS)),
        "dep063": bool(error)
        or not contract
        or not all(contract.get(k, False) for k in (dep063_keys or DEP063_KEYS)),
        "dep068": bool(error)
        or not contract
        or not all(contract.get(k, False) for k in (dep068_keys or DEP068_KEYS)),
        # the old scope boundary (declaration only): now expected False
        "p0_only": bool(
            static.get("dispatch_identifiers") == []
            and static.get("execute_batch_has_handlers_param") is False
            and static.get("action_has_schema_field") is False
        ),
    }
    return {
        "available": True,
        "root": str(root),
        "measured_by": "ast+twin",
        "sources": {
            "tools": TOOLS_SOURCE,
            "dispatch": DISPATCH_SOURCE,
            "orchestrator": ORCHESTRATOR_SOURCE,
            "reasoning": REASONING_SOURCE,
        },
        "static": static,
        "measured": measured,
        "contract": contract,
        "contract_held": sum(1 for v in contract.values() if v),
        "contract_total": len(contract),
        "error": error,
        "flags": flags,
        "open_items": [
            "DEP-065 · per-tool grant",
            "DEP-066 · LLM tool slots",
            "DEP-067 · AWAITING_INPUT",
        ],
    }
