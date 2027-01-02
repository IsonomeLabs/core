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

What it deliberately did **not** add — the panel reports each as an open
follow-up, not as a regression:

  - no dispatch / handler map (DEP-063): ``tools.py`` names no handler and
    ``execute_batch`` still takes ONE ``executor_fn`` for every action;
  - no argument validation (DEP-063): nothing calls the schema;
  - ``Action`` is still 12 fields with a bare ``tool_name: str`` and no
    schema field.

``flags["dep062"]`` fires when any contract statement stops holding.
``flags["p0_only"]`` is the scope boundary and is expected True: it says the
surface declares and validates nothing.  A tools module that suddenly grows a
handler without a contract statement would flip it, which is the point.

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
    }
    return facts, True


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
    }


def _contract(static: dict[str, Any], measured: dict[str, Any]) -> dict[str, bool]:
    tools = measured.get("tools", {})
    digest = measured.get("digest", {})
    vocab = measured.get("vocabulary", {})
    lookup = measured.get("lookup", {})
    listing = measured.get("listing", {})
    action = measured.get("action", {})
    pillar = measured.get("pillar", {})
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
        # declaration only: no dispatcher in the module, Action unchanged, one executor
        "declaration_only_no_dispatch": bool(
            static.get("dispatch_identifiers") == []
            and static.get("imports_allowed_only")
            and static.get("imports_mcp") is False
            and action.get("field_count") == ACTION_FIELD_COUNT
            and action.get("has_schema_field") is False
            and action.get("tool_name_is_str")
            and static.get("action_field_count") == ACTION_FIELD_COUNT
            and static.get("action_has_schema_field") is False
            and static.get("action_tool_name_annotated")
            and static.get("execute_batch_has_handlers_param") is False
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
            "flags": {"dep062": True, "p0_only": True},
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
    flags = {
        "dep062": bool(error) or not contract or not all(contract.values()),
        # scope boundary, expected: 0 dispatch identifiers, one executor, no schema on Action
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
            "DEP-063 · dispatcher + argument validation",
            "DEP-064 · annotations → action risk",
            "DEP-065 · per-tool grant",
            "DEP-066 · LLM tool slots",
            "DEP-067 · AWAITING_INPUT",
        ],
    }
