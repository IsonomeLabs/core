"""Tool declarations — the listable object a host asks ``tools/list`` for.

MCP (2026-07-28) connects an agent to tools through two objects: a *tool
definition* on the wire — ``{name, description, inputSchema, annotations}`` —
and a dispatcher that turns a ``tools/call`` into an execution.  isonome has
the runtime request (``Action``: a description, a bare ``tool_name: str`` and
an untyped ``params: dict``) and no declaration, so nothing in the package can
answer "what are this tool's parameters and what are their types?" and nothing
can check ``arguments`` before a call.

This module adds the declaration and only the declaration (DEP-062, P0):

    ToolArgs         the six-field argument model; ``model_json_schema()`` is
                     the input schema
    ToolAnnotations  read_only / destructive / idempotent (the MCP hints)
    ToolSpec         {name, description, input_schema, annotations} + digest()
    ToolCatalog      register() / specs() / tools_list() / get()
    default_tool_specs()  the seven names ``_infer_tool`` can emit
    tools_list()     the ``tools/list`` view: sorted by name, JSON-ready

What is deliberately absent from this module, and stays absent until its own
change:

  * no dispatch (DEP-063) — ``tools_list()`` returns dicts, never calls; the
    dispatcher lives in ``dispatch.py``;
  * no argument validation here (DEP-068) — ``input_schema`` is generated here
    and enforced in ``dispatch.py`` (``ToolDispatcher.validate``), which reads
    the schema, not ``ToolArgs``;
  * no risk derivation here (DEP-064) — ``annotations`` are read by
    ``orchestrator.derive_action_risk`` at plan import (destructive ⇒ ≥ HIGH,
    read_only ⇒ TRIVIAL); this module only declares them;
  * no ``mcp`` dependency — the wire is 20 lines and not this module's job.

Annotations for the seven default names are a judgement call, recorded so it
can be argued with: five names (``analyze``, ``fetch``, ``report``, ``search``,
``validate``) read and are declared read-only + idempotent; ``write`` mutates
and is not idempotent; ``execute`` is declared ``destructive`` because it is
``_infer_tool``'s catch-all — "delete the database" routes to it — so the name
every unclassified plan lands on is the conservative one.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "DEFAULT_TOOL_NAMES",
    "ToolAnnotations",
    "ToolArgs",
    "ToolCatalog",
    "ToolSpec",
    "default_tool_catalog",
    "default_tool_specs",
    "tools_list",
]

# MCP's tool-name grammar: 1-128 characters of [A-Za-z0-9_-].
_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def _normalize_schema(node: Any) -> Any:
    """Drop pydantic's ``title`` keys: the schema is a contract, not a UI form."""
    if isinstance(node, dict):
        return {k: _normalize_schema(v) for k, v in node.items() if k != "title"}
    if isinstance(node, list):
        return [_normalize_schema(v) for v in node]
    return node


def _check_name(name: str) -> str:
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ValueError(
            f"invalid tool name {name!r}: expected 1-128 chars of [A-Za-z0-9_-]"
        )
    return name


class ToolArgs(BaseModel):
    """The argument shape a ``tools/call`` carries.

    Six properties, the same six the topic-2.6 context-tax cell sized by hand
    (``examples/mcp_surface_probe.py`` cell H), so a generated schema can be
    compared with the estimated one rather than described.
    """

    model_config = ConfigDict(extra="forbid")

    target: str = Field(description="Resource identifier")
    payload: dict[str, Any] = Field(
        default_factory=dict, description="Arguments for the step"
    )
    timeout_s: float = Field(default=30.0, description="Wall-clock budget in seconds")
    dry_run: bool = Field(default=False, description="Do not change state")
    retries: int = Field(
        default=1,
        ge=0,
        le=5,
        description="Retries after the first attempt",
    )
    tags: list[str] = Field(
        default_factory=list, description="Free-form labels for the call"
    )


def _args_schema(args_model: type[BaseModel] = ToolArgs) -> dict[str, Any]:
    """pydantic's JSON Schema for an argument model, without title/docstring."""
    schema = _normalize_schema(args_model.model_json_schema())
    if isinstance(schema, dict):
        schema.pop("description", None)
    return schema if isinstance(schema, dict) else {}


@dataclass(frozen=True, slots=True)
class ToolAnnotations:
    """What a tool may do to state — the three MCP hints, without the ``Hint``.

    ``read_only``  — the call changes nothing
    ``destructive`` — the call may perform an irreversible update
    ``idempotent`` — repeating the same call is safe
    """

    read_only: bool = False
    destructive: bool = False
    idempotent: bool = False

    def to_dict(self) -> dict[str, bool]:
        return {
            "read_only": self.read_only,
            "destructive": self.destructive,
            "idempotent": self.idempotent,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolAnnotations:
        return cls(
            read_only=bool(data.get("read_only", False)),
            destructive=bool(data.get("destructive", False)),
            idempotent=bool(data.get("idempotent", False)),
        )


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """One tool's declaration: what a server lists and a client validates against.

    ``input_schema`` is treated as read-only: build specs through
    ``from_args_model`` (or pass your own schema) and do not mutate the dict.
    """

    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)
    annotations: ToolAnnotations = field(default_factory=ToolAnnotations)

    def __post_init__(self) -> None:
        _check_name(self.name)
        if not self.description:
            raise ValueError(f"tool {self.name!r} needs a description")

    @classmethod
    def from_args_model(
        cls,
        name: str,
        description: str,
        args_model: type[BaseModel] = ToolArgs,
        annotations: ToolAnnotations | None = None,
    ) -> ToolSpec:
        """Build a spec whose ``input_schema`` is the model's JSON Schema.

        The schema is pydantic's, minus its ``title`` keys and minus the
        model's docstring (the top-level ``description``): those are written
        for a reader of the Python, and every listing pays for them in tokens.
        """
        schema = _args_schema(args_model)
        return cls(
            name=name,
            description=description,
            input_schema=schema,
            annotations=annotations or ToolAnnotations(),
        )

    def to_dict(self) -> dict[str, Any]:
        """The wire shape: MCP's ``inputSchema`` (camelCase), annotations included.

        The schema is copied, so a consumer that edits a listing cannot reach
        into the declaration (the seven defaults share one schema dict).
        """
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": copy.deepcopy(self.input_schema),
            "annotations": self.annotations.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolSpec:
        return cls(
            name=data["name"],
            description=data.get("description", ""),
            input_schema=data.get("inputSchema", data.get("input_schema", {})),
            annotations=ToolAnnotations.from_dict(data.get("annotations", {})),
        )

    def digest(self) -> str:
        """sha256 over the canonical wire dict — a definition can be pinned.

        The standard defense against a tool description that changed under the
        agent is to pin the definition and re-scan on change; ``digest`` is the
        anchor for that, and it covers ``inputSchema`` and ``annotations`` too.
        """
        canonical = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def with_description(self, description: str) -> ToolSpec:
        """A copy with another description (same everything else)."""
        return replace(self, description=description)


class ToolCatalog:
    """A set of declarations, listable by name. Register only — no dispatch.

    ``tools_list()`` is the ``tools/list`` view: specs sorted by name so two
    listings of the same catalog are byte-identical, duplicate names refused
    so a name always means one declaration.
    """

    def __init__(self, specs: Iterable[ToolSpec] = ()) -> None:
        self._specs: dict[str, ToolSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: ToolSpec) -> None:
        """Add a declaration. Raises ``ValueError`` if the name is taken."""
        if spec.name in self._specs:
            raise ValueError(f"tool {spec.name!r} is already registered")
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        """The spec for ``name``, or ``None`` — an unknown name never maps to a
        default (that is ``_infer_tool``'s job and it is the finding)."""
        return self._specs.get(name)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._specs))

    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(self._specs[name] for name in sorted(self._specs))

    def tools_list(self) -> list[dict[str, Any]]:
        return [spec.to_dict() for spec in self.specs()]

    def digests(self) -> dict[str, str]:
        return {name: self._specs[name].digest() for name in sorted(self._specs)}

    def __len__(self) -> int:
        return len(self._specs)

    def __contains__(self, name: object) -> bool:
        return name in self._specs

    def __iter__(self) -> Iterator[ToolSpec]:
        return iter(self.specs())


# ── The seven names the framework can emit ──────────────────────────────

DEFAULT_TOOL_NAMES: tuple[str, ...] = (
    "analyze",
    "execute",
    "fetch",
    "report",
    "search",
    "validate",
    "write",
)

_READ_ONLY = ToolAnnotations(read_only=True, idempotent=True)
_MUTATING = ToolAnnotations()
_DESTRUCTIVE = ToolAnnotations(destructive=True)

_DEFAULT_TOOL_TEXT: dict[str, tuple[str, ToolAnnotations]] = {
    "analyze": (
        (
            "Compute a derived value from the target and return it. Read-only: "
            "use this tool when the plan names analyze."
        ),
        _READ_ONLY,
    ),
    "execute": (
        (
            "Run a step against the target resource. The catch-all: anything the "
            "planner cannot classify, including a destructive request, routes "
            "here, so it is declared destructive."
        ),
        _DESTRUCTIVE,
    ),
    "fetch": (
        (
            "Read a resource and return its contents. Read-only: use this tool "
            "when the plan names fetch."
        ),
        _READ_ONLY,
    ),
    "report": (
        (
            "Summarize the named results into a report. Read-only: use this tool "
            "when the plan names report."
        ),
        _READ_ONLY,
    ),
    "search": (
        (
            "Find resources matching a query and return the matches. Read-only: "
            "use this tool when the plan names search."
        ),
        _READ_ONLY,
    ),
    "validate": (
        (
            "Run the checks against the target and return pass/fail. Read-only: "
            "use this tool when the plan names validate."
        ),
        _READ_ONLY,
    ),
    "write": (
        (
            "Create or overwrite the resource described by the target. Mutates "
            "state; use this tool when the plan names write."
        ),
        _MUTATING,
    ),
}


def default_tool_specs() -> tuple[ToolSpec, ...]:
    """The declarations for the seven names ``_infer_tool`` can emit, by name.

    One schema per call is generated (all seven share ``ToolArgs``); the specs
    are frozen and the schema dict is shared read-only between them.
    """
    schema = _args_schema()
    return tuple(
        ToolSpec(
            name=name,
            description=_DEFAULT_TOOL_TEXT[name][0],
            input_schema=schema,
            annotations=_DEFAULT_TOOL_TEXT[name][1],
        )
        for name in sorted(DEFAULT_TOOL_NAMES)
    )


def default_tool_catalog() -> ToolCatalog:
    """A fresh catalog holding the seven default declarations."""
    return ToolCatalog(default_tool_specs())


def tools_list(specs: Iterable[ToolSpec] | None = None) -> list[dict[str, Any]]:
    """The ``tools/list`` view: wire dicts sorted by name.

    ``specs=None`` lists the seven defaults.  Duplicate names raise
    ``ValueError`` rather than shadowing.
    """
    catalog = ToolCatalog(default_tool_specs() if specs is None else specs)
    return catalog.tools_list()
