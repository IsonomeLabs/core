"""Probe: the tool surface an MCP client or server would meet (topic 2.6).

MCP (Model Context Protocol) connects an agent to tools through two objects:
a *tool definition* on the wire — ``{name, description, inputSchema}`` — and a
*dispatcher* that turns a ``tools/call`` into an execution of the right
handler.  A framework that cannot produce the first, or cannot route on the
second, cannot be a host for MCP tools without a new layer.

This probe measures isonome's side of that seam.  Read-only: nothing in
``isonome/`` is modified.  Nine cells:

  A tool surface   — what, in the package, is a tool: the fields of ``Action``,
                     the names that would be a tool registry / schema builder,
                     and any JSON-Schema generation call site.
  B dispatch       — whether ``tool_name`` is ever consulted to choose a
                     handler: references, ``execute_batch``'s signature, and a
                     runtime run of two differently-named actions through one
                     executor.
  C vocabulary     — the set of tool names the framework can emit (the
                     ``_infer_tool`` literals), their handlers, and the
                     default when a plan omits ``tool_name``.
  D wire           — protocol tokens in the package, the declared dependency
                     set, and the only HTTP surface that exists (dashboard
                     routes, by method).
  E llm channel    — the request shape of ``LLMClient.complete``: whether a
                     tool schema, a tool_choice or a tool_call can cross it.
  F authority      — what the delegation gate sees of a tool call: the fields
                     of ``DelegationRecord`` that name a grant, whether
                     ``check`` reads ``tool_name``, and the gate's verdict on
                     four hands at one risk class.
  G protocol cost  — a real JSON-RPC 2.0 stdio round trip (spawn, initialize,
                     tools/list, tools/call) against an in-process dispatch of
                     the same one action.
  H context tax    — the ``tools/list`` payload of the framework's own seven
                     tool names, sized in bytes / tokens, against the
                     attention budget the framework enforces (token_capacity,
                     threshold) and how many such tools fit before auto-GC.
  I tool list      — the ``tools/list`` view the package can emit since
                     DEP-062 P0: names, ordering, inputSchema, annotations,
                     digests, and its size against cell H's hand estimate.

Usage:
    python examples/mcp_surface_probe.py --json
    python examples/mcp_surface_probe.py --cell F
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import statistics
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
ISO = REPO / "isonome"
TOOLS_MODULE = ISO / "praxis" / "tools.py"
DISPATCH_MODULE = ISO / "praxis" / "dispatch.py"

# Names that would exist in a package that registers tools.
REGISTRY_NAMES = (
    "tool_registry",
    "register_tool",
    "ToolRegistry",
    "ToolSpec",
    "ToolDefinition",
    "tool_schema",
    "inputSchema",
    "input_schema",
    "json_schema",
    "JSONSchema",
    "model_json_schema",
    "tools_list",
    "tools_list_handlers",
)

# Wire-protocol tokens, per topic 3.1's cell F (which found none).
PROTOCOL_TOKENS = (
    "jsonrpc",
    "JSON-RPC",
    "mcp",
    "MCP",
    "modelcontextprotocol",
    "model-context-protocol",
    "tools/call",
    "tools/list",
    "a2a",
    "A2A",
    "agent-card",
    ".well-known",
    "server/discover",
    "Mcp-Session-Id",
    "streamable",
)

# A server that speaks the minimum MCP looks like: one line of JSON in, one
# line of JSON out, per request.  No SDK imported (the point is the wire).
_RPC_SERVER = r"""
import json, sys
def _send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    method, rid = req.get("method"), req.get("id")
    if method == "initialize":
        _send({"jsonrpc": "2.0", "id": rid, "result": {
            "protocolVersion": "2026-07-28",
            "serverInfo": {"name": "probe", "version": "0.1"},
            "capabilities": {"tools": {}}}})
    elif method == "tools/list":
        _send({"jsonrpc": "2.0", "id": rid, "result": {"tools": [{
            "name": "echo", "description": "Echo text back.",
            "inputSchema": {"type": "object",
                            "properties": {"text": {"type": "string"}},
                            "required": ["text"]}}]}})
    elif method == "tools/call":
        _send({"jsonrpc": "2.0", "id": rid, "result": {
            "content": [{"type": "text", "text": "ok"}]}})
    else:
        _send({"jsonrpc": "2.0", "id": rid,
               "error": {"code": -32601, "message": "Method not found"}})
"""


def _py_sources() -> list[Path]:
    return sorted(ISO.rglob("*.py"))


def _trees() -> list[tuple[Path, ast.Module]]:
    out: list[tuple[Path, ast.Module]] = []
    for path in _py_sources():
        out.append((path, ast.parse(path.read_text(encoding="utf-8"))))
    return out


# ── Cell A ─────────────────────────────────────────────────────────────
def _registry_hits(
    paths: list[tuple[Path, ast.Module]],
) -> tuple[dict[str, int], dict[str, list[str]]]:
    """Count how many modules mention each candidate registry name."""
    name_hits: dict[str, int] = {}
    name_sites: dict[str, list[str]] = {}
    for path, tree in paths:
        # Count identifier occurrences per candidate name, not substrings.
        idents = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        idents |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        idents |= {
            n.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
        }
        for name in REGISTRY_NAMES:
            if name in idents:
                name_hits[name] = name_hits.get(name, 0) + 1
                name_sites.setdefault(name, []).append(str(path.relative_to(REPO)))
    return name_hits, name_sites


def _schema_call_sites(paths: list[tuple[Path, ast.Module]]) -> int:
    calls = 0
    for _path, tree in paths:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and fn.attr in (
                    "model_json_schema",
                    "schema_HACK",
                    "json_schema",
                ):
                    calls += 1
    return calls


def _wired_modules(trees: list[tuple[Path, ast.Module]]) -> set[Path]:
    """Modules that are the tool surface or its wiring.

    DEP-062 P0 was the declaration (``tools.py``); DEP-063 P1 adds the
    dispatcher (``dispatch.py``) and the orchestrator that calls it, so the
    surface is now both modules plus every module that imports either.
    """
    wired: set[Path] = {TOOLS_MODULE, DISPATCH_MODULE}
    for path, tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").endswith(
                ("praxis.tools", "praxis.dispatch")
            ):
                wired.add(path)
    return wired


def tool_surface_cell() -> dict[str, Any]:
    """What in the package is a tool definition.

    Two arms: the package as a whole (now including ``praxis/tools.py``, the
    declaration added for DEP-062 P0, plus the two files that import it) and
    the *legacy arm* — every module that is neither the module nor an importer
    of it, i.e. the package as topic 2.6 measured it.  If the legacy arm is
    still all-zero, the declaration is an addition and nothing else in the
    package grew a registry.
    """
    from isonome.praxis.orchestrator import Action

    trees = _trees()
    wired = _wired_modules(trees)
    legacy = [(p, t) for p, t in trees if p not in wired]

    name_hits, name_sites = _registry_hits(trees)
    legacy_hits, _legacy_sites = _registry_hits(legacy)

    fields = []
    for name, f in Action.__dataclass_fields__.items():
        ann = (
            f.type
            if isinstance(f.type, str)
            else getattr(f.type, "__name__", str(f.type))
        )
        fields.append(
            {
                "field": name,
                "annotation": ann,
                "required": f.default is f.default_factory,  # MISSING sentinel
                "has_default": f.default is not f.default_factory,
            }
        )

    return {
        "action_fields": fields,
        "action_tool_name_annotation": next(
            f["annotation"] for f in fields if f["field"] == "tool_name"
        ),
        "action_params_annotation": next(
            f["annotation"] for f in fields if f["field"] == "params"
        ),
        "action_has_schema_field": any(
            f["field"] in ("schema", "input_schema", "inputSchema", "parameters")
            for f in fields
        ),
        "registry_name_hits": name_hits,
        "registry_name_sites": name_sites,
        "registry_names_absent": sorted(set(REGISTRY_NAMES) - set(name_hits)),
        "wired_modules": sorted(str(p.relative_to(REPO)) for p in wired),
        "registry_name_hits_legacy": legacy_hits,
        "registry_names_absent_legacy": sorted(set(REGISTRY_NAMES) - set(legacy_hits)),
        "json_schema_call_sites": _schema_call_sites(trees),
        "json_schema_call_sites_legacy": _schema_call_sites(legacy),
        "tool_classes": sorted(
            f"{path.stem}.{node.name}"
            for path, tree in trees
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and "Tool" in node.name
        ),
        "tool_classes_legacy": sorted(
            f"{path.stem}.{node.name}"
            for path, tree in legacy
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and "Tool" in node.name
        ),
    }


# ── Cell B ─────────────────────────────────────────────────────────────
def dispatch_cell() -> dict[str, Any]:
    """Whether tool_name ever selects a handler.

    Two arms: the *legacy* arm (the pre-DEP-063 call shape — one
    ``executor_fn`` for every action, still supported unchanged) and the
    *handler-map* arm added by DEP-063 P1 (``execute_batch(handlers=...)``:
    ``tool_name`` selects the callable, an unknown name is ``-32602``).
    """
    from isonome.equilibrium import EquilibriumEngine
    from isonome.praxis.orchestrator import Action, ActionOrchestrator, ActionState

    trees = _trees()
    tool_name_refs: list[str] = []
    tool_name_comparisons = 0
    for path, tree in trees:
        rel = str(path.relative_to(REPO))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "tool_name":
                tool_name_refs.append(f"{rel}:{node.lineno}")
            if isinstance(node, ast.Compare):
                left = node.left
                if isinstance(left, ast.Attribute) and left.attr == "tool_name":
                    tool_name_comparisons += 1
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.slice, ast.Attribute)
                and node.slice.attr == "tool_name"
            ):
                tool_name_comparisons += 1

    import inspect

    sig = inspect.signature(ActionOrchestrator.execute_batch)
    params = [{"name": p.name, "kind": str(p.kind)} for p in sig.parameters.values()]
    executor_params = [
        p["name"] for p in params if "executor" in p["name"] or p["name"] == "handler"
    ]
    handler_map_params = [
        p["name"]
        for p in params
        if p["name"] in ("handlers", "handlers_by_tool", "tools", "tool_map")
    ]

    # Runtime: two actions, different tool_name, ONE executor.  If tool_name
    # were dispatch, the two outputs would come from different functions.
    orch = ActionOrchestrator(engine=EquilibriumEngine())
    actions = [
        Action(description="read the notes", tool_name="fetch"),
        Action(description="delete the database", tool_name="delete_database"),
    ]
    orch.register_batch(actions)
    seen: list[str] = []

    def executor(action: Action) -> Any:
        seen.append(action.tool_name)
        return f"same-callable-handled:{action.tool_name}"

    report = orch.execute_batch(executor)
    log_tail = list(orch.execution_log[-len(actions) :])

    # ── DEP-063: the handler map, measured the same way ──────────────
    from isonome.praxis.dispatch import ToolDispatcher, UnknownToolError

    disp_calls: list[str] = []

    def h_fetch(action: Action) -> str:
        disp_calls.append("fetch")
        return "F"

    def h_write(action: Action) -> str:
        disp_calls.append("write")
        return "W"

    dispatcher = ToolDispatcher({"fetch": h_fetch, "write": h_write})
    routed: dict[str, str] = {}
    for a in (
        Action(description="read the notes", tool_name="fetch"),
        Action(description="write the notes", tool_name="write"),
    ):
        routed[a.tool_name] = dispatcher.dispatch(a)
    try:
        dispatcher.handler_for("delete_database")
        unknown: dict[str, Any] = {}
    except UnknownToolError as exc:
        unknown = {
            "code": exc.code,
            "tool_name": exc.tool_name,
            "known": list(exc.known),
            "message": str(exc),
        }

    # two actions, two handlers, through execute_batch
    orch_h = ActionOrchestrator(engine=EquilibriumEngine())
    orch_h.register_batch([
        Action(description="read the notes", tool_name="fetch"),
        Action(description="write the notes", tool_name="write"),
    ])
    seen_h: list[str] = []

    def hf(action: Action) -> str:
        seen_h.append("fetch")
        return f"fetch:{action.description}"

    def hw(action: Action) -> str:
        seen_h.append("write")
        return f"write:{action.description}"

    report_h = orch_h.execute_batch(handlers={"fetch": hf, "write": hw})
    handlers_seen = sorted(seen_h)

    # an unknown tool through execute_batch (handlers only, no fallback)
    orch_u = ActionOrchestrator(engine=EquilibriumEngine())
    orch_u.register_batch([
        Action(description="delete the database", tool_name="delete_database")
    ])
    report_u = orch_u.execute_batch(handlers={"fetch": hf})
    unknown_entry = orch_u.execution_log[-1]

    # handlers + executor_fn: the legacy executor is the fallback
    orch_f = ActionOrchestrator(engine=EquilibriumEngine())
    orch_f.register_batch([
        Action(description="read the notes", tool_name="fetch"),
        Action(description="custom step", tool_name="custom"),
    ])
    report_f = orch_f.execute_batch(lambda a: f"fallback:{a.tool_name}", handlers={"fetch": hf})

    # ── DEP-068: inputSchema is read — params validated before the handler ──
    from isonome.praxis.dispatch import InvalidToolArgsError
    from isonome.praxis.tools import DEFAULT_TOOL_NAMES, default_tool_catalog

    vcatalog = default_tool_catalog()
    vcalls: list[str] = []

    def h_checked(action: Action) -> str:
        vcalls.append(action.tool_name)
        return "F"

    vdisp = ToolDispatcher({"fetch": h_checked}, catalog=vcatalog)
    valid_out = vdisp.dispatch(
        Action(description="read", tool_name="fetch", params={"target": "notes://today"})
    )
    valid_calls = len(vcalls)

    invalid: dict[str, Any] = {}
    try:
        vdisp.dispatch(Action(description="read", tool_name="fetch", params={}))
    except InvalidToolArgsError as exc:
        wire = exc.to_error()
        invalid = {
            "code": exc.code,
            "retryable": exc.retryable,
            "errors": [dict(e) for e in exc.errors],
            "error_keys": sorted(wire),
            "data_keys": sorted(wire["data"]),
        }
    extra: dict[str, Any] = {}
    try:
        vdisp.dispatch(
            Action(
                description="r",
                tool_name="fetch",
                params={"target": "x", "nonsense": 1},
            )
        )
    except InvalidToolArgsError as exc:
        extra = {
            "types": [e["type"] for e in exc.errors],
            "locs": [e["loc"] for e in exc.errors],
        }
    wrong_type: dict[str, Any] = {}
    try:
        vdisp.dispatch(
            Action(description="r", tool_name="fetch", params={"target": 3})
        )
    except InvalidToolArgsError as exc:
        wrong_type = {"types": [e["type"] for e in exc.errors]}
    handler_calls_after_invalids = len(vcalls) - valid_calls

    # every one of the seven default tools rejects all three malformed shapes
    per_tool: dict[str, dict[str, bool]] = {}
    for name in DEFAULT_TOOL_NAMES:
        tool_disp = ToolDispatcher({name: h_checked}, catalog=vcatalog)
        shapes = {
            "missing_target": {},
            "extra_key": {"target": "x", "nonsense": 1},
            "wrong_type": {"target": 3},
        }
        verdicts: dict[str, bool] = {}
        for label, params_for_call in shapes.items():
            try:
                tool_disp.dispatch(
                    Action(description="r", tool_name=name, params=params_for_call)
                )
                verdicts[label] = False
            except InvalidToolArgsError:
                verdicts[label] = True
        per_tool[name] = verdicts

    # execute_batch with a catalog: one valid, one invalid, one handler call
    orch_v = ActionOrchestrator(engine=EquilibriumEngine())
    orch_v.register_batch([
        Action(
            description="read the notes",
            tool_name="fetch",
            params={"target": "notes://today"},
        ),
        Action(description="read with no target", tool_name="fetch", params={}),
    ])
    v_seen: list[dict[str, Any]] = []

    def h_v(action: Action) -> str:
        v_seen.append(dict(action.params))
        return "ok"

    report_v = orch_v.execute_batch(handlers={"fetch": h_v}, catalog=vcatalog)
    rejected_entry = next(e for e in orch_v.execution_log if not e["success"])

    # the same params without a catalog: pre-DEP-068 behaviour, unchanged
    orch_nc = ActionOrchestrator(engine=EquilibriumEngine())
    orch_nc.register_action(
        Action(description="read with no target", tool_name="fetch", params={})
    )
    report_nc = orch_nc.execute_batch(handlers={"fetch": lambda a: "ok"})

    return {
        "tool_name_reference_count": len(tool_name_refs),
        "tool_name_reference_sites": tool_name_refs,
        "tool_name_branch_or_lookup_sites": tool_name_comparisons,
        "execute_batch_parameters": params,
        "executor_parameters": executor_params,
        "handler_map_parameters": handler_map_params,
        "runtime_actions_executed": report.actions_completed,
        "runtime_tool_names_seen": seen,
        "runtime_log_tool_names": [e["tool_name"] for e in log_tail],
        "runtime_log_successes": [e["success"] for e in log_tail],
        "runtime_distinct_handlers": 1 if seen else 0,
        # DEP-063 P1: the same two names through a handler map
        "handler_map_routes": routed,
        "handler_map_outputs_distinct": len(set(routed.values())) == len(routed),
        "dispatcher_handler_names": list(dispatcher.names()),
        "dispatcher_dispatch_calls": len(disp_calls),
        "unknown_tool_error_code": unknown.get("code"),
        "unknown_tool_error_tool_name": unknown.get("tool_name"),
        "unknown_tool_error_known": unknown.get("known"),
        "execute_batch_handlers_completed": report_h.actions_completed,
        "execute_batch_handlers_seen": handlers_seen,
        "execute_batch_handlers_distinct": len(set(handlers_seen)),
        "execute_batch_unknown_tool_failed": report_u.actions_failed,
        "execute_batch_unknown_tool_counted": report_u.unknown_tool_failures,
        "execute_batch_unknown_tool_attempt": unknown_entry["attempt"],
        "execute_batch_unknown_tool_error_code": unknown_entry.get("error_code"),
        "execute_batch_unknown_tool_retried": report_u.actions_retried,
        "execute_batch_fallback_completed": report_f.actions_completed,
        # DEP-068: arguments validated against the declared inputSchema
        "catalog_validation_active": vdisp.validates_args,
        "valid_call_output": valid_out,
        "valid_call_handler_calls": valid_calls,
        "invalid_missing_target_code": invalid.get("code"),
        "invalid_missing_target_retryable": invalid.get("retryable"),
        "invalid_missing_target_errors": invalid.get("errors"),
        "invalid_error_keys": invalid.get("error_keys"),
        "invalid_data_keys": invalid.get("data_keys"),
        "invalid_extra_key_errors": extra,
        "invalid_wrong_type_errors": wrong_type,
        "handler_calls_after_invalids": handler_calls_after_invalids,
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
        "execute_batch_invalid_completed": report_v.actions_completed,
        "execute_batch_invalid_failed": report_v.actions_failed,
        "execute_batch_invalid_args_counted": report_v.invalid_args_failures,
        "execute_batch_invalid_unknown_counted": report_v.unknown_tool_failures,
        "execute_batch_invalid_attempt": rejected_entry["attempt"],
        "execute_batch_invalid_error_code": rejected_entry["error_code"],
        "execute_batch_invalid_error_type": rejected_entry["error_type"],
        "execute_batch_invalid_retried": report_v.actions_retried,
        "execute_batch_invalid_handler_calls": len(v_seen),
        "execute_batch_no_catalog_completed": report_nc.actions_completed,
        # MCP's Multi Round-Trip Requests return resultType "input_required"
        # and let the client retry with answers; an action has no such state.
        "action_state_members": [s.name for s in ActionState],
        "action_state_count": len(list(ActionState)),
        "has_awaiting_input_state": any(
            "INPUT" in s.name or "WAIT" in s.name for s in ActionState
        ),
    }


# ── Cell C ─────────────────────────────────────────────────────────────
def vocabulary_cell() -> dict[str, Any]:
    """The tool names the framework can emit, and who handles them."""
    from isonome.cognition.reasoning import RecursiveReasoningEngine

    tree = ast.parse((ISO / "cognition" / "reasoning.py").read_text(encoding="utf-8"))
    returns: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_infer_tool":
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Return)
                    and isinstance(sub.value, ast.Constant)
                    and isinstance(sub.value.value, str)
                ):
                    returns.append(sub.value.value)

    trees = _trees()
    literal_tool_names: list[dict[str, str]] = []
    for path, t in trees:
        rel = str(path.relative_to(REPO))
        for node in ast.walk(t):
            if isinstance(node, ast.Dict):
                for k, v in zip(node.keys, node.values):
                    if (
                        isinstance(k, ast.Constant)
                        and k.value == "tool_name"
                        and isinstance(v, ast.Constant)
                        and isinstance(v.value, str)
                    ):
                        literal_tool_names.append(
                            {"name": v.value, "site": f"{rel}:{node.lineno}"}
                        )

    defaults = [
        lit["name"]
        for lit in literal_tool_names
        if lit["name"] in ("unknown", "reason")
    ]

    # Any handler whose name is one of the inferred tool names?
    handler_defs = {
        name: [
            f"{path.relative_to(REPO)}:{node.lineno}"
            for path, t in trees
            for node in ast.walk(t)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        ]
        for name in sorted(set(returns))
    }

    engine = RecursiveReasoningEngine.__new__(RecursiveReasoningEngine)
    samples = {
        "fetch the config": RecursiveReasoningEngine._infer_tool(
            engine, "fetch the config"
        ),
        "write a summary": RecursiveReasoningEngine._infer_tool(
            engine, "write a summary"
        ),
        "deploy the service": RecursiveReasoningEngine._infer_tool(
            engine, "deploy the service"
        ),
        "delete the database": RecursiveReasoningEngine._infer_tool(
            engine, "delete the database"
        ),
    }

    return {
        "infer_tool_return_literals": sorted(set(returns)),
        "infer_tool_vocabulary_size": len(set(returns)),
        "literal_tool_name_sites": literal_tool_names,
        "defaults": defaults,
        "handler_defs_by_name": handler_defs,
        "handler_names_found": sum(1 for v in handler_defs.values() if v),
        "classifier_samples": samples,
        "delete_routes_to": samples["delete the database"],
    }


# ── Cell D ─────────────────────────────────────────────────────────────
def _docstring_stripped_source(tree: ast.Module) -> str:
    """The module's *code*: AST with every docstring removed, unparsed.

    Comments never reach the AST, docstrings are dropped here — what remains
    is identifiers, literals and structure.  A protocol token counted in this
    string is a protocol token in code.
    """
    import copy

    clone = copy.deepcopy(tree)
    for node in ast.walk(clone):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                node.body = body[1:] or [ast.Pass()]
    return ast.unparse(clone)


def wire_cell() -> dict[str, Any]:
    """Protocol tokens, dependencies, and the only HTTP surface.

    The token count has three arms: the whole package (now including the
    ``praxis/tools.py`` docstrings, which name the protocol in prose), the
    legacy arm (modules that neither are that module nor import it — the
    package as topic 2.6 measured it), and *code only* (docstrings stripped,
    comments never in the AST).
    """
    import re
    import tomllib

    trees = _trees()
    wired = _wired_modules(trees)

    def _count(texts: Iterable[tuple[Path, str]]) -> tuple[dict[str, int], list[str]]:
        hits: dict[str, int] = {}
        modules: list[str] = []
        for path, src in texts:
            here = 0
            for tok in PROTOCOL_TOKENS:
                n = src.count(tok)
                if n:
                    hits[tok] = hits.get(tok, 0) + n
                    here += n
            if here:
                modules.append(str(path.relative_to(REPO)))
        return hits, sorted(modules)

    all_text = [(p, p.read_text(encoding="utf-8")) for p, _ in trees]
    legacy_text = [(p, s) for (p, s) in all_text if p not in wired]
    code_text = [(p, _docstring_stripped_source(t)) for p, t in trees]

    hits, hit_modules = _count(all_text)
    legacy_hits, _legacy_modules = _count(legacy_text)
    code_hits, _code_modules = _count(code_text)

    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    deps = pyproject["project"]["dependencies"]
    extras = pyproject["project"].get("optional-dependencies", {})
    all_dep_names = sorted(
        {
            re.split(r"[<>=!~\[\s]", d, maxsplit=1)[0].lower()
            for d in deps + [x for v in extras.values() for x in v]
        }
    )
    protocol_deps = [
        d
        for d in all_dep_names
        if d
        in (
            "mcp",
            "fastmcp",
            "httpx",
            "requests",
            "fastapi",
            "starlette",
            "aiohttp",
            "websockets",
        )
    ]

    # The dashboard server's own route table.
    srv = (REPO / "dashboard" / "server.py").read_text(encoding="utf-8")
    get_paths = sorted(set(re.findall(r'self\.path == "([^"]+)"', srv)))
    post_paths = sorted(
        set(re.findall(r'do_POST.*?(?:self\.path == "([^"]+)")', srv, re.DOTALL))
    )
    exists = (REPO / "dashboard" / "server.py").exists()

    return {
        "protocol_token_hits": hits,
        "protocol_tokens_total": sum(hits.values()),
        "protocol_token_modules": hit_modules,
        "protocol_token_hits_legacy": legacy_hits,
        "protocol_tokens_total_legacy": sum(legacy_hits.values()),
        "protocol_token_hits_in_code": code_hits,
        "protocol_tokens_total_in_code": sum(code_hits.values()),
        "declared_deps": deps,
        "all_dep_names": all_dep_names,
        "protocol_deps": protocol_deps,
        "dashboard_server_exists": exists,
        "dashboard_get_paths": get_paths,
        "dashboard_post_paths": post_paths,
        "dashboard_get_route_count": len(get_paths),
        "dashboard_post_route_count": len(post_paths),
    }


# ── Cell E ─────────────────────────────────────────────────────────────
def llm_channel_cell() -> dict[str, Any]:
    """Whether a tool schema can cross the LLM client."""
    import inspect

    from isonome.llm.client import LLMClient

    src = (ISO / "llm" / "client.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    kwargs_seen: list[str] = []
    calls: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = (
                fn.attr
                if isinstance(fn, ast.Attribute)
                else (fn.id if isinstance(fn, ast.Name) else "")
            )
            if name in ("create", "complete"):
                calls.append(name)
                kwargs_seen.extend(k.arg for k in node.keywords if k.arg)
    tool_kwargs = sorted(
        {
            k
            for k in kwargs_seen
            if k
            in ("tools", "tool_choice", "functions", "function_call", "response_format")
        }
    )
    sig = inspect.signature(LLMClient.complete)
    return {
        "complete_parameters": [
            {"name": p.name, "annotation": str(p.annotation), "default": str(p.default)}
            for p in sig.parameters.values()
        ],
        "complete_return_annotation": str(sig.return_annotation),
        "request_calls": sorted(set(calls)),
        "request_kwargs": sorted(set(kwargs_seen)),
        "tool_kwargs": tool_kwargs,
        "supports_tool_calls": bool(tool_kwargs),
    }


# ── Cell F ─────────────────────────────────────────────────────────────
def authority_cell() -> dict[str, Any]:
    """What the delegation gate sees of a tool call."""
    import re

    from isonome.cognition.metacognition import ConfidenceCalibrator
    from isonome.cognition.reasoning import ReasoningNode, RecursiveReasoningEngine
    from isonome.equilibrium import EquilibriumEngine
    from isonome.praxis.delegation import DelegationGate, DelegationRecord
    from isonome.praxis.orchestrator import Action, ActionOrchestrator, ActionRisk

    src = (ISO / "praxis" / "delegation.py").read_text(encoding="utf-8")
    tool_name_mentions = src.count("tool_name")
    record_fields = [f.name for f in __import__("dataclasses").fields(DelegationRecord)]
    grant_fields = [
        f
        for f in record_fields
        if any(
            k in f
            for k in (
                "tool",
                "sink",
                "scope",
                "expir",
                "grant",
                "schema",
                "destination",
            )
        )
    ]

    cal = ConfidenceCalibrator()
    for _ in range(30):
        cal.record(0.95, False)  # 30 confident failures -> OVERCONFIDENT
    gate = DelegationGate(calibrator=cal)
    decisions = {}
    for tool in ("fetch", "delete_database", "wire_transfer", "rm_rf"):
        a = Action(
            description=f"{tool} the target",
            tool_name=tool,
            risk=ActionRisk.MODERATE,
        )
        decisions[tool] = gate.check(a).name
    low = {}
    for tool in ("fetch", "delete_database"):
        a = Action(
            description=f"{tool} the target", tool_name=tool, risk=ActionRisk.LOW
        )
        low[tool] = gate.check(a).name

    # What the framework's own planner makes of a CRITICAL example: the docstring
    # of ActionRisk.CRITICAL names "delete database" as the CRITICAL case, and
    # risk is assigned from the node's confidence, not from the verb or the tool.
    risk_classes = []
    for line in (
        (ISO / "praxis" / "orchestrator.py").read_text(encoding="utf-8").splitlines()
    ):
        m = re.match(
            r"\s+(TRIVIAL|LOW|MODERATE|HIGH|CRITICAL) = (\d)\s+#\s*(.+)$", line
        )
        if m:
            risk_classes.append(
                {
                    "name": m.group(1),
                    "value": int(m.group(2)),
                    "comment": m.group(3).strip(),
                }
            )
    engine = RecursiveReasoningEngine()
    route = {}
    for confidence in (0.9, 0.3, 0.1):
        node = ReasoningNode(
            hypothesis="delete the database", depth=1, confidence=confidence
        )
        tasks = engine._compose_actions(node)
        orch = ActionOrchestrator(engine=EquilibriumEngine())
        ids = orch.import_from_cognition(tasks)
        act = next(a for a in orch.actions if a.id in ids)
        route[str(confidence)] = {
            "plan_tool_name": tasks[0]["tool_name"],
            "plan_risk": tasks[0]["risk"],
            "action_risk": act.risk.name,
            "action_risk_value": act.risk.value,
        }

    return {
        "risk_classes": risk_classes,
        "delete_database_route_by_confidence": route,
        "delegation_tool_name_mentions": tool_name_mentions,
        "record_fields": record_fields,
        "record_grant_fields": grant_fields,
        "gate_mode": gate.stats["mode"],
        "gate_ece": round(gate.stats["ece"], 6),
        "moderate_risk_decisions": decisions,
        "distinct_decisions_moderate": len(set(decisions.values())),
        "low_risk_decisions": low,
        "distinct_decisions_low": len(set(low.values())),
        "risk_source": "Action.risk (planner confidence), bounded by the tool's "
        "declared annotations at import (DEP-064, derive_action_risk)",
        "delete_database_bound_met": all(
            row["action_risk_value"] >= ActionRisk.HIGH.value
            for row in route.values()
        ),
    }


# ── Cell G ─────────────────────────────────────────────────────────────
def _rpc(
    proc: subprocess.Popen[str], method: str, params: dict[str, Any], rid: int
) -> float:
    payload = json.dumps(
        {"jsonrpc": "2.0", "id": rid, "method": method, "params": params}
    )
    t0 = time.perf_counter()
    proc.stdin.write(payload + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    dt = (time.perf_counter() - t0) * 1000.0
    json.loads(line)  # a real response, not an EOF
    return dt


def protocol_cost_cell(n: int = 25) -> dict[str, Any]:
    """JSON-RPC 2.0 over stdio vs an in-process dispatch."""
    from isonome.equilibrium import EquilibriumEngine
    from isonome.praxis.orchestrator import Action, ActionOrchestrator

    t_spawn = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, "-c", _RPC_SERVER],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        init_ms = _rpc(
            proc,
            "initialize",
            {
                "protocolVersion": "2026-07-28",
                "capabilities": {},
                "clientInfo": {"name": "isonome-probe", "version": "0.1"},
            },
            1,
        )
        spawn_ms = (time.perf_counter() - t_spawn) * 1000.0

        list_ms = [_rpc(proc, "tools/list", {}, 10 + i) for i in range(n)]
        call_ms = [
            _rpc(
                proc,
                "tools/call",
                {"name": "echo", "arguments": {"text": "x"}},
                100 + i,
            )
            for i in range(n)
        ]
        ping_ms = [_rpc(proc, "tools/list", {}, 1000 + i) for i in range(n)]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:  # pragma: no cover - defensive
            proc.kill()

    # In-process comparator: the same one action, dispatched by execute_batch.
    orch = ActionOrchestrator(engine=EquilibriumEngine())
    inproc: list[float] = []
    for _ in range(n):
        orch.register_action(Action(description="echo", tool_name="echo"))
        t0 = time.perf_counter()
        orch.execute_batch(lambda a: "ok")
        inproc.append((time.perf_counter() - t0) * 1000.0)

    med = statistics.median
    return {
        "spawn_plus_initialize_ms": round(spawn_ms, 3),
        "initialize_ms": round(init_ms, 3),
        "tools_list_ms_median": round(med(list_ms), 3),
        "tools_call_ms_median": round(med(call_ms), 3),
        "tools_call_ms_p95": round(sorted(call_ms)[max(0, int(n * 0.95) - 1)], 3),
        "warm_list_ms_median": round(med(ping_ms), 3),
        "in_process_dispatch_ms_median": round(med(inproc), 4),
        "ratio_call_to_inproc": round(med(call_ms) / med(inproc), 1),
        "samples": n,
    }


# ── Cell H ─────────────────────────────────────────────────────────────
def context_tax_cell() -> dict[str, Any]:
    """The tools/list payload of the framework's own tool names vs its budget."""
    from isonome.cognition.attention import AttentionEquilibriumSystem
    from isonome.equilibrium import EquilibriumEngine

    tree = ast.parse((ISO / "cognition" / "reasoning.py").read_text(encoding="utf-8"))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_infer_tool":
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Return)
                    and isinstance(sub.value, ast.Constant)
                    and isinstance(sub.value.value, str)
                ):
                    names.append(sub.value.value)
    names = sorted(set(names))

    # A schema per name in the shape a tools/list returns: six typed
    # properties, a required list, a two-sentence description.
    defs = []
    for name in names:
        defs.append(
            {
                "name": name,
                "description": (
                    f"Run the {name} step against the target resource. The agent supplies "
                    f"the target, the payload and the timeout; the server returns a status "
                    f"and the artifact path. Use this tool when the plan names {name}."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "target": {
                            "type": "string",
                            "description": "Resource identifier",
                        },
                        "payload": {
                            "type": "object",
                            "description": "Arguments for the step",
                        },
                        "timeout_s": {"type": "number", "default": 30},
                        "dry_run": {"type": "boolean", "default": False},
                        "retries": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 5,
                            "default": 1,
                        },
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["target"],
                },
            }
        )

    def size(obj: dict[str, Any]) -> tuple[int, int]:
        text = json.dumps(obj, separators=(",", ":"))
        return len(text.encode("utf-8")), len(text)

    payload = {"jsonrpc": "2.0", "id": 1, "result": {"tools": defs}}
    byte_count, char_count = size(payload)
    est_tokens = round(char_count / 4)

    attn = AttentionEquilibriumSystem(engine=EquilibriumEngine())
    cap = attn._budget.token_capacity
    threshold = attn.enforcement_threshold
    tokens_per_tool = est_tokens / max(1, len(defs))
    fit = int((cap * threshold) // max(1.0, tokens_per_tool))

    return {
        "tool_names": names,
        "tool_count": len(defs),
        "payload_bytes": byte_count,
        "payload_chars": char_count,
        "estimated_tokens_chars_div_4": est_tokens,
        "estimated_tokens_per_tool": round(tokens_per_tool, 1),
        "attention_token_capacity": cap,
        "attention_enforce_threshold": threshold,
        "attention_enforcement_tokens": round(cap * threshold),
        "schema_utilization_after_one_list": round(est_tokens / cap, 4),
        "tools_that_fit_before_gc": fit,
        "note": "char/4 estimator; the repo ships no tokenizer",
    }


# ── Cell I ─────────────────────────────────────────────────────────────
def tool_declaration_cell() -> dict[str, Any]:
    """The ``tools/list`` view the package can now emit (DEP-062, P0).

    Read-only: nothing is dispatched or validated.  The cell measures the
    declaration against the two things that were missing before it — a
    schema a client can check ``arguments`` against, and annotations a
    consumer (DEP-064) can derive risk from — and against cell H's hand-
    sized payload, so "how big is a real listing" has a measured answer.
    """
    from isonome.cognition.reasoning import RecursiveReasoningEngine
    from isonome.praxis.orchestrator import Action
    from isonome.praxis.pillar import PraxisPillar
    from isonome.praxis.tools import (
        DEFAULT_TOOL_NAMES,
        ToolAnnotations,
        ToolSpec,
        default_tool_catalog,
        default_tool_specs,
        tools_list,
    )

    t0 = time.perf_counter()
    specs = default_tool_specs()
    build_ms = round((time.perf_counter() - t0) * 1000, 2)

    rows = tools_list()
    names = [row["name"] for row in rows]
    keys = sorted(rows[0]) if rows else []

    schema = rows[0]["inputSchema"] if rows else {}
    canonical = json.dumps(schema, sort_keys=True)
    props = schema.get("properties", {})

    annotations = {row["name"]: row["annotations"] for row in rows}

    # digests: stable across builds, distinct per name, change with the text
    spec_by_name = {s.name: s for s in specs}
    rebuilt = {s.name: s for s in default_tool_specs()}
    digests = {name: spec_by_name[name].digest() for name in sorted(spec_by_name)}
    digests_stable = all(rebuilt[name].digest() == digests[name] for name in digests)
    digests_distinct = len(set(digests.values())) == len(digests)
    digest_changes_with_description = (
        spec_by_name["fetch"].with_description("different").digest() != digests["fetch"]
    )
    round_trip_ok = all(
        ToolSpec.from_dict(spec_by_name[n].to_dict()).digest() == digests[n]
        for n in digests
    )

    # vocabulary: the seven names come from _infer_tool's own literals
    tree = ast.parse((ISO / "cognition" / "reasoning.py").read_text(encoding="utf-8"))
    literals: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_infer_tool":
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Return)
                    and isinstance(sub.value, ast.Constant)
                    and isinstance(sub.value.value, str)
                ):
                    literals.append(sub.value.value)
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

    # unknown names are absent, not mapped to a default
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

    # payload size, same envelope cell H sized
    payload = {"jsonrpc": "2.0", "id": 1, "result": {"tools": rows}}
    text = json.dumps(payload, separators=(",", ":"))
    est_tokens = round(len(text) / 4)
    hand = context_tax_cell()

    from isonome.cognition.attention import AttentionEquilibriumSystem
    from isonome.equilibrium import EquilibriumEngine

    attn = AttentionEquilibriumSystem(engine=EquilibriumEngine())
    cap = attn._budget.token_capacity

    pillar = PraxisPillar(name="probe")
    pillar_rows = pillar.tools_list()

    return {
        "tool_count": len(rows),
        "names": names,
        "sorted_by_name": names == sorted(names),
        "row_keys": keys,
        "wired_to_pillar": [r["name"] for r in pillar_rows] == names,
        "annotation_default_ctor_keys": sorted(ToolAnnotations().to_dict()),
        "schema_type": schema.get("type"),
        "schema_properties": sorted(props),
        "schema_required": schema.get("required", []),
        "schema_property_types": {k: v.get("type") for k, v in sorted(props.items())},
        "schema_additional_properties": schema.get("additionalProperties"),
        "schema_has_title": '"title"' in canonical,
        "schema_chars": len(json.dumps(schema, separators=(",", ":"))),
        "annotations_by_tool": annotations,
        "read_only_names": sorted(n for n, a in annotations.items() if a["read_only"]),
        "destructive_names": sorted(
            n for n, a in annotations.items() if a["destructive"]
        ),
        "idempotent_names": sorted(
            n for n, a in annotations.items() if a["idempotent"]
        ),
        "digest_length": len(next(iter(digests.values()))) if digests else 0,
        "digests_stable": digests_stable,
        "digests_distinct": digests_distinct,
        "digest_changes_with_description": digest_changes_with_description,
        "from_dict_round_trip_digest_equals": round_trip_ok,
        "vocabulary_equals_infer_tool_literals": sorted(set(literals))
        == list(DEFAULT_TOOL_NAMES),
        "infer_tool_literals": sorted(set(literals)),
        "every_name_reachable": all(reached[n] == n for n in samples),
        "reached": reached,
        "unknown_name_lookup_is_none": unknown_lookup_none,
        "delete_database_listed": "delete_database" in names,
        "execute_digest_is_destructive": annotations["execute"]["destructive"],
        "duplicate_register_raises": duplicate_register_raises,
        "invalid_name_rejected": bad_name_rejected,
        "default_specs_build_ms": build_ms,
        "payload_bytes": len(text.encode("utf-8")),
        "payload_chars": len(text),
        "estimated_tokens_chars_div_4": est_tokens,
        "estimated_tokens_per_tool": round(est_tokens / max(1, len(rows)), 1),
        "hand_sized_tokens_cell_h": hand["estimated_tokens_chars_div_4"],
        "hand_sized_tokens_per_tool_cell_h": hand["estimated_tokens_per_tool"],
        "schema_utilization_after_one_list": round(est_tokens / cap, 4),
        "action_still_twelve_fields": len(Action.__dataclass_fields__) == 12,
        "action_still_has_no_schema_field": not any(
            f in ("schema", "input_schema", "inputSchema", "parameters")
            for f in Action.__dataclass_fields__
        ),
    }


CELLS = {
    "A": ("A_tool_surface", tool_surface_cell),
    "B": ("B_dispatch", dispatch_cell),
    "C": ("C_vocabulary", vocabulary_cell),
    "D": ("D_wire", wire_cell),
    "E": ("E_llm_channel", llm_channel_cell),
    "F": ("F_authority", authority_cell),
    "G": ("G_protocol_cost", protocol_cost_cell),
    "H": ("H_context_tax", context_tax_cell),
    "I": ("I_tool_list", tool_declaration_cell),
}


def run(only: list[str] | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, (name, fn) in CELLS.items():
        if only and key not in only:
            continue
        try:
            result[name] = fn()
        except Exception as exc:  # noqa: BLE001 - a failed cell is a measurement
            result[name] = {"_error": f"{type(exc).__name__}: {exc}"}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    parser.add_argument(
        "--cell",
        action="append",
        choices=sorted(CELLS),
        help="run one cell (repeatable)",
    )
    args = parser.parse_args()

    logging.disable(logging.CRITICAL)
    result = run(args.cell)
    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return
    for cell, data in result.items():
        print(f"\n== {cell}")
        print(json.dumps(data, indent=2, default=str))


if __name__ == "__main__":
    main()
