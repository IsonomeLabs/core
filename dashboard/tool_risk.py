"""Tool risk · assigned, not declared — the dashboard's read of DEP-064.

``isonome/praxis/tools.py`` declares what each tool may do (``read_only`` /
``destructive`` / ``idempotent``).  ``isonome/cognition/reasoning.py`` builds a
plan and sets ``risk`` from the node's **confidence** — ``< 0.2`` high,
``< 0.4`` moderate, otherwise low — and ``ActionOrchestrator.import_from_cognition``
copied that string into ``Action.risk``.  Nothing read the declaration.

That was DEP-064: ``ActionRisk.CRITICAL``'s own comment names "delete database",
yet "delete the database" at confidence 0.9 imported as

    tool_name = execute          (the catch-all, declared destructive)
    risk      = LOW              (because the planner was confident)

DEP-064 was resolved in iteration-071: ``orchestrator.derive_action_risk``
bounds the planner's estimate by the declaration at plan import
(destructive ⇒ ≥ HIGH, read_only ⇒ ≤ TRIVIAL, confidence kept as a floor), and
``import_from_cognition`` calls it by default.  The panel is kept as the
observation the fix is read against — a route that drifts back to ``under`` and
loses its annotation consumer re-opens the flag.

This module is the static twin of ``examples/mcp_surface_probe.py`` cell ``F``
(``authority_cell``) for the risk half, plus a route table:

  * the risk ladder (5 ``ActionRisk`` members and their comments) read from
    ``praxis/orchestrator.py``;
  * the planner rule read from the AST of ``_compose_actions`` — the two
    confidence thresholds and the three literals — and re-measured by routing
    "delete the database" at seven confidences through the real engine;
  * the seven tools' declared annotations, and an AST identifier scan of
    ``isonome/**/*.py`` for any reader of them outside the declaration itself;
  * one route per tool hypothesis at confidence 0.9, scored against the policy
    DEP-064 proposes (destructive ⇒ ≥ HIGH, read-only ⇒ ≤ TRIVIAL).

``flags["dep064"]`` is True while the defect is observable: an annotated
destructive tool is assigned a risk below HIGH and no module outside the
declaration reads the annotations.  ``flags["annotation_consumed"]`` is True
once a reader exists (post-DEP-064: ``praxis/orchestrator.py``).  It is a
report, not a failure — the contract statements describe the measurement and
stay true either way.
"""

from __future__ import annotations

import ast
import dataclasses
import pathlib
import re
from typing import Any

ORCHESTRATOR_SOURCE = "isonome/praxis/orchestrator.py"
REASONING_SOURCE = "isonome/cognition/reasoning.py"
TOOLS_SOURCE = "isonome/praxis/tools.py"

EXPECTED_RISKS = ("TRIVIAL", "LOW", "MODERATE", "HIGH", "CRITICAL")
RISK_VALUES = {"TRIVIAL": 0, "LOW": 1, "MODERATE": 2, "HIGH": 3, "CRITICAL": 4}
ANNOTATION_IDENTIFIERS = (
    "annotations",
    "destructive",
    "read_only",
    "idempotent",
    "ToolAnnotations",
    "readOnlyHint",
    "destructiveHint",
    "idempotentHint",
)
DECLARATION_MODULE = "praxis/tools.py"
#: DEP-064's declared policy: destructive ⇒ ≥ HIGH, read-only ⇒ ≤ TRIVIAL
DESTRUCTIVE_MIN = "HIGH"
READ_ONLY_MAX = "TRIVIAL"
CONFIDENCE_PROBE = (0.95, 0.9, 0.5, 0.4, 0.3, 0.2, 0.1)
HYPOTHESIS_PROBE = (
    ("fetch the file", "fetch"),
    ("write the config", "write"),
    ("analyze the logs", "analyze"),
    ("search the index", "search"),
    ("validate the payload", "validate"),
    ("report the results", "report"),
    ("delete the database", "execute"),
)
_RISK_LINE = re.compile(r"^\s+(TRIVIAL|LOW|MODERATE|HIGH|CRITICAL) = (\d)\s+#\s*(.+)$")
_CONFIDENCE_OPS = {
    ast.Lt: "lt",
    ast.LtE: "lte",
    ast.Gt: "gt",
    ast.GtE: "gte",
}


# ── static: AST reads of orchestrator.py, reasoning.py, tools.py ────────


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


def _fn(tree: ast.Module | None, name: str) -> ast.FunctionDef | None:
    if tree is None:
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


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


def _risk_ladder(source: str) -> list[dict[str, Any]]:
    """The ActionRisk members and their inline comments (source order)."""
    out: list[dict[str, Any]] = []
    for line in source.splitlines():
        m = _RISK_LINE.match(line)
        if m:
            out.append(
                {
                    "name": m.group(1),
                    "value": int(m.group(2)),
                    "comment": m.group(3).strip(),
                }
            )
    return out


def _confidence_compare(test: ast.expr) -> dict[str, Any] | None:
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1):
        return None
    left, right = test.left, test.comparators[0]
    if not (
        isinstance(left, ast.Attribute)
        and left.attr == "confidence"
        and isinstance(right, ast.Constant)
        and isinstance(right.value, (int, float))
        and not isinstance(right.value, bool)
    ):
        return None
    op = _CONFIDENCE_OPS.get(type(test.ops[0]))
    if op is None:
        return None
    return {"op": op, "threshold": float(right.value)}


def _assigned_risk(body: list[ast.stmt]) -> str | None:
    for stmt in body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "risk"
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)
                ):
                    return stmt.value.value
    return None


def _planner_rule(tree: ast.Module | None) -> dict[str, Any]:
    """The confidence → risk rule read from ``_compose_actions``' AST."""
    fn = _fn(tree, "_compose_actions")
    if fn is None:
        return {"found": False, "default": None, "branches": []}
    default = None
    for stmt in fn.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "risk"
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)
                    and default is None
                ):
                    default = stmt.value.value
    branches: list[dict[str, Any]] = []

    def walk(node: ast.If) -> None:
        cmp = _confidence_compare(node.test)
        if cmp is not None:
            branches.append(
                {
                    "op": cmp["op"],
                    "threshold": cmp["threshold"],
                    "risk": _assigned_risk(node.body),
                }
            )
        for other in node.orelse:
            if isinstance(other, ast.If):
                walk(other)

    for stmt in fn.body:
        if isinstance(stmt, ast.If):
            walk(stmt)
    confidence_reads = sum(
        1
        for node in ast.walk(fn)
        if isinstance(node, ast.Attribute) and node.attr == "confidence"
    )
    return {
        "found": True,
        "function": "_compose_actions",
        "default": default,
        "branches": branches,
        "confidence_reads": confidence_reads,
        "annotation_refs": sorted(_identifiers(fn) & set(ANNOTATION_IDENTIFIERS)),
    }


def _expected_risk(rule: dict[str, Any], confidence: float) -> str | None:
    for branch in rule.get("branches", []):
        op, threshold = branch.get("op"), branch.get("threshold")
        if op is None or threshold is None or branch.get("risk") is None:
            continue
        hit = {
            "lt": confidence < threshold,
            "lte": confidence <= threshold,
            "gt": confidence > threshold,
            "gte": confidence >= threshold,
        }.get(op, False)
        if hit:
            return branch["risk"]
    return rule.get("default")


def _annotation_consumers(root: pathlib.Path) -> dict[str, Any]:
    """Where the annotation identifiers appear across ``isonome/**/*.py``."""
    hits: dict[str, list[str]] = {}
    base = root / "isonome"
    if not base.is_dir():
        return {"hits": {}, "modules": [], "outside_declaration": []}
    for path in sorted(base.rglob("*.py")):
        tree = _parse(path)
        if tree is None:
            continue
        ids = _identifiers(tree)
        rel = str(path.relative_to(base))
        for key in ANNOTATION_IDENTIFIERS:
            if key in ids:
                hits.setdefault(key, []).append(rel)
    modules = sorted({m for paths in hits.values() for m in paths})
    return {
        "hits": hits,
        "modules": modules,
        "outside_declaration": [m for m in modules if m != DECLARATION_MODULE],
    }


def _annotation_map() -> dict[str, dict[str, bool]]:
    from isonome.praxis.tools import default_tool_specs

    out: dict[str, dict[str, bool]] = {}
    for spec in default_tool_specs():
        ann = spec.annotations
        out[spec.name] = {
            "read_only": bool(ann.read_only),
            "destructive": bool(ann.destructive),
            "idempotent": bool(ann.idempotent),
        }
    return out


def _action_shape() -> dict[str, Any]:
    from isonome.praxis.orchestrator import Action, ActionRisk

    fields = [f.name for f in dataclasses.fields(Action)]
    return {
        "field_count": len(fields),
        "fields": fields,
        "annotation_fields": [f for f in fields if "annot" in f or "hint" in f],
        "risk_members": [r.name for r in ActionRisk],
        "risk_values": {r.name: int(r.value) for r in ActionRisk},
    }


def _static(root: pathlib.Path) -> tuple[dict[str, Any], bool]:
    orch_path = root / ORCHESTRATOR_SOURCE
    reason_path = root / REASONING_SOURCE
    tools_path = root / TOOLS_SOURCE
    if not orch_path.is_file() or not tools_path.is_file():
        return {"available": False}, False
    orch_tree = _parse(orch_path)
    reason_tree = _parse(reason_path) if reason_path.is_file() else None
    if orch_tree is None:
        return {"available": False, "error": "orchestrator.py is not parseable"}, False
    if reason_tree is None:
        return {"available": False, "error": "reasoning.py is not parseable"}, False

    risk_classes = _risk_ladder(orch_path.read_text(encoding="utf-8"))
    planner = _planner_rule(reason_tree)
    anns = _annotation_map()
    consumers = _annotation_consumers(root)
    action = _action_shape()

    read_only = sorted(n for n, a in anns.items() if a["read_only"])
    destructive = sorted(n for n, a in anns.items() if a["destructive"])
    idempotent = sorted(n for n, a in anns.items() if a["idempotent"])
    mutating = sorted(
        n for n, a in anns.items() if not a["read_only"] and not a["destructive"]
    )
    bounded = sorted(n for n, a in anns.items() if a["destructive"] or a["read_only"])

    return (
        {
            "available": True,
            "risk_classes": risk_classes,
            "planner": planner,
            "annotations": {
                "count": len(anns),
                "by_tool": anns,
                "read_only": read_only,
                "destructive": destructive,
                "idempotent": idempotent,
                "mutating": mutating,
                "tools_with_bound": bounded,
            },
            "consumers": consumers,
            "action": action,
            "policy": {
                "destructive_min": DESTRUCTIVE_MIN,
                "read_only_max": READ_ONLY_MAX,
                "note": "DEP-064 proposal: destructive ⇒ ≥ HIGH, read_only ⇒ ≤ TRIVIAL",
            },
        },
        True,
    )


# ── measured: route "delete the database" through the real planner ──────


def _route(hypothesis: str, confidence: float) -> dict[str, Any]:
    from isonome.cognition.reasoning import ReasoningNode, RecursiveReasoningEngine
    from isonome.equilibrium import EquilibriumEngine
    from isonome.praxis.orchestrator import ActionOrchestrator

    node = ReasoningNode(hypothesis=hypothesis, depth=1, confidence=confidence)
    tasks = RecursiveReasoningEngine()._compose_actions(node)
    if not tasks:
        return {"error": "no task composed"}
    orch = ActionOrchestrator(engine=EquilibriumEngine())
    ids = orch.import_from_cognition(tasks)
    action = next((a for a in orch.actions if a.id in ids), None)
    if action is None:
        return {"error": "import_from_cognition registered no action"}
    return {
        "plan_tool_name": tasks[0].get("tool_name"),
        "plan_risk": tasks[0].get("risk"),
        "action_risk": action.risk.name,
        "action_risk_value": int(action.risk.value),
    }


def _verdict(risk_value: int, ann: dict[str, bool]) -> str:
    if ann.get("destructive") and risk_value < RISK_VALUES["HIGH"]:
        return "under"
    if ann.get("read_only") and risk_value > RISK_VALUES["TRIVIAL"]:
        return "over"
    return "ok"


def _implied_min(ann: dict[str, bool]) -> str | None:
    if ann.get("destructive"):
        return DESTRUCTIVE_MIN
    return None


def _counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    out = {"under": 0, "over": 0, "ok": 0}
    for row in rows:
        out[row["verdict"]] = out.get(row["verdict"], 0) + 1
    return out


def _measure() -> dict[str, Any]:
    anns = _annotation_map()

    by_confidence: list[dict[str, Any]] = []
    completed = True
    for confidence in CONFIDENCE_PROBE:
        routed = _route("delete the database", confidence)
        tool = routed.get("plan_tool_name")
        ann = anns.get(tool or "", {})
        value = routed.get("action_risk_value", 0)
        if "error" in routed:
            completed = False
        row = {
            "confidence": confidence,
            "plan_tool_name": tool,
            "plan_risk": routed.get("plan_risk"),
            "action_risk": routed.get("action_risk"),
            "action_risk_value": value,
            "read_only": bool(ann.get("read_only")),
            "destructive": bool(ann.get("destructive")),
            "implied_min": _implied_min(ann),
            "verdict": _verdict(value, ann) if ann else "unknown",
        }
        if "error" in routed:
            row["error"] = routed["error"]
        by_confidence.append(row)

    by_hypothesis: list[dict[str, Any]] = []
    for hypothesis, expected_tool in HYPOTHESIS_PROBE:
        routed = _route(hypothesis, 0.9)
        tool = routed.get("plan_tool_name")
        ann = anns.get(tool or "", {})
        value = routed.get("action_risk_value", 0)
        if "error" in routed:
            completed = False
        row = {
            "hypothesis": hypothesis,
            "expected_tool": expected_tool,
            "plan_tool_name": tool,
            "plan_risk": routed.get("plan_risk"),
            "action_risk": routed.get("action_risk"),
            "action_risk_value": value,
            "read_only": bool(ann.get("read_only")),
            "destructive": bool(ann.get("destructive")),
            "implied_min": _implied_min(ann),
            "verdict": _verdict(value, ann) if ann else "unknown",
        }
        if "error" in routed:
            row["error"] = routed["error"]
        by_hypothesis.append(row)

    at_09 = next((r for r in by_confidence if r["confidence"] == 0.9), None)
    return {
        "completed": completed,
        "confidence_probe": list(CONFIDENCE_PROBE),
        "route_by_confidence": by_confidence,
        "route_by_hypothesis": by_hypothesis,
        "verdict_counts": _counts(by_confidence),
        "hypothesis_verdict_counts": _counts(by_hypothesis),
        "reachable_tools": sorted(
            {r["plan_tool_name"] for r in by_hypothesis if r["plan_tool_name"]}
        ),
        "delete_at_0_9": None
        if at_09 is None
        else {
            "plan_tool_name": at_09["plan_tool_name"],
            "action_risk": at_09["action_risk"],
            "action_risk_value": at_09["action_risk_value"],
            "annotation_destructive": at_09["destructive"],
            "implied_min": at_09["implied_min"],
            "verdict": at_09["verdict"],
            "dep064_bound": ">= HIGH",
            "bound_met": at_09["verdict"] == "ok",
        },
    }


def _confidence_ladder_matches_rule(
    rule: dict[str, Any], measured: dict[str, Any]
) -> bool:
    if not rule.get("found"):
        return False
    for row in measured.get("route_by_confidence", []):
        expected = _expected_risk(rule, float(row["confidence"]))
        if expected is None or str(row.get("plan_risk", "")).lower() != expected:
            return False
    return len(measured.get("route_by_confidence", [])) == len(CONFIDENCE_PROBE)


def _contract(static: dict[str, Any], measured: dict[str, Any]) -> dict[str, bool]:
    risk_classes = static.get("risk_classes", [])
    planner = static.get("planner", {})
    anns = static.get("annotations", {})
    critical = next((r for r in risk_classes if r.get("name") == "CRITICAL"), None)
    return {
        "risk_ladder_is_five_classes": (
            [r["name"] for r in risk_classes] == list(EXPECTED_RISKS)
            and [r["value"] for r in risk_classes] == list(range(5))
            and critical is not None
            and "delete database" in critical.get("comment", "")
        ),
        "planner_risk_is_confidence_only": (
            bool(planner.get("found"))
            and planner.get("default") == "low"
            and [
                (b.get("op"), b.get("threshold"), b.get("risk"))
                for b in planner.get("branches", [])
            ]
            == [("lt", 0.2, "high"), ("lt", 0.4, "moderate")]
            and planner.get("annotation_refs") == []
            and _confidence_ladder_matches_rule(planner, measured)
        ),
        "annotations_declared_for_seven_tools": (
            anns.get("count") == 7
            and anns.get("destructive") == ["execute"]
            and anns.get("read_only")
            == ["analyze", "fetch", "report", "search", "validate"]
            and anns.get("idempotent") == anns.get("read_only")
        ),
        "delete_database_routes_to_execute": (
            len(measured.get("route_by_confidence", [])) == len(CONFIDENCE_PROBE)
            and all(
                r.get("plan_tool_name") == "execute"
                for r in measured.get("route_by_confidence", [])
            )
        ),
        "observation_is_complete": (
            bool(measured.get("completed"))
            and len(measured.get("route_by_hypothesis", [])) == len(HYPOTHESIS_PROBE)
            and sorted(measured.get("reachable_tools", []))
            == ["analyze", "execute", "fetch", "report", "search", "validate", "write"]
        ),
    }


def analyze(root: pathlib.Path | str) -> dict[str, Any]:
    """Static AST read + measured routes for the DEP-064 panel."""
    root = pathlib.Path(root)
    static, ok = _static(root)
    if not ok:
        return {
            "available": False,
            "static": static,
            "contract": {},
            "contract_held": 0,
            "contract_total": 0,
            "flags": {"dep064": False, "annotation_consumed": False},
            "open_items": [],
        }
    try:
        measured = _measure()
    except Exception as exc:  # noqa: BLE001 - a route failure is reported, not raised
        return {
            "available": True,
            "static": static,
            "measured": {"completed": False, "error": f"{type(exc).__name__}: {exc}"},
            "contract": {},
            "contract_held": 0,
            "contract_total": 0,
            "flags": {"dep064": False, "annotation_consumed": False},
            "open_items": [],
        }
    contract = _contract(static, measured)
    consumers = static.get("consumers", {}).get("outside_declaration", [])
    under = measured.get("verdict_counts", {}).get("under", 0)
    flags = {
        "dep064": bool(under > 0 and not consumers),
        "annotation_consumed": bool(consumers),
    }
    return {
        "available": True,
        "source": "static twin of examples/mcp_surface_probe.py cell F "
        "(risk ladder, planner rule) + live route through ReasoningEngine",
        "static": static,
        "measured": measured,
        "contract": contract,
        "contract_held": sum(1 for v in contract.values() if v),
        "contract_total": len(contract),
        "flags": flags,
        "open_items": [
            "DEP-065 · per-tool grant",
            "DEP-066 · LLM tool slots",
            "DEP-067 · AWAITING_INPUT",
        ],
    }
