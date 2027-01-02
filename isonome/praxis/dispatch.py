"""Tool dispatch — routing an ``Action`` to a handler by ``tool_name``.

DEP-063, roadmap P1.  DEP-062 gave the framework a declaration (``tools.py``:
seven ``ToolSpec``s and a ``tools/list`` view); this module gives it the second
half of the MCP seam: a handler map keyed by ``tool_name``, so two actions
named ``fetch`` and ``delete_database`` no longer run through one callable.

    UnknownToolError   typed failure; ``code`` is JSON-RPC ``-32602``
                       (Invalid params / unknown tool) and ``to_error()`` is
                       the ``{"code", "message", "data"}`` object
    ToolDispatcher     handlers: Mapping[str, Callable[[Action], Any]]
                       + optional fallback (the legacy single executor)
                       + optional catalog (rules out handlers for names that
                       were never declared)

DEP-068 adds the other half of the seam: **argument validation**.  When the
dispatcher is given a ``ToolCatalog`` (the declaration), ``validate(action)``
checks ``action.params`` against that tool's ``inputSchema`` before the
handler runs, and a bad call raises ``InvalidToolArgsError`` — same wire shape
and code (``-32602``) as an unknown tool, ``data.errors`` naming each field,
never retried.  The schema is the contract: the validator reads
``input_schema``, not the Python model, and it does not coerce.  With no
catalog there is no declaration and nothing to check, so the pre-DEP-068
``handlers=`` / ``executor_fn=`` callers keep their exact behaviour.

What is deliberately absent, and stays absent until its own change:

  * no risk derivation here (DEP-064) — ``annotations`` are read at plan import
    by ``orchestrator.derive_action_risk``, not by the dispatcher;
  * no per-tool grant (DEP-065), no LLM tool slots (DEP-066), no
    ``AWAITING_INPUT`` (DEP-067);
  * no ``mcp`` dependency — routing happens in-process.

The declaration lives in ``tools.py`` and this module does not import
``orchestrator.py`` at module scope: ``Action`` is a ``TYPE_CHECKING`` name
and only ``.tool_name`` is ever read, so there is no import cycle.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any

from isonome.praxis.tools import ToolCatalog

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids the cycle
    from isonome.praxis.orchestrator import Action

__all__ = [
    "IGNORED_SCHEMA_KEYWORDS",
    "INVALID_ARGS_CODE",
    "SUPPORTED_SCHEMA_KEYWORDS",
    "TOOL_NOT_FOUND_CODE",
    "InvalidToolArgsError",
    "ToolDispatcher",
    "UnknownToolError",
    "validate_tool_args",
]

#: JSON-RPC 2.0 "Invalid params" — the code MCP maps a bad tool call to.
TOOL_NOT_FOUND_CODE = -32602
#: A bad-argument call is the same JSON-RPC error class as an unknown tool.
INVALID_ARGS_CODE = TOOL_NOT_FOUND_CODE

#: The JSON Schema keywords ``validate_tool_args`` enforces — the subset
#: pydantic emits for ``ToolArgs``.  Anything else in a schema is ignored
#: rather than guessed at; a schema this validator cannot read is a later
#: DEP, not a silent pass.
SUPPORTED_SCHEMA_KEYWORDS = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "enum",
        "const",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
    }
)

#: Schema keywords that carry documentation, not a constraint — read past, not
#: enforced.  ``default`` is what the caller's omission means, not a check.
IGNORED_SCHEMA_KEYWORDS = frozenset({"default", "description", "examples", "title"})

#: JSON type name → predicate.  ``bool`` is an ``int`` in Python and is not
#: an ``integer`` or a ``number`` in JSON.
_TYPE_CHECKS: dict[str, Callable[[Any], bool]] = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "null": lambda v: v is None,
}


def _err(loc: list[Any], msg: str, kind: str) -> dict[str, Any]:
    return {"loc": loc, "msg": msg, "type": kind}


def _check_node(
    value: Any, schema: Any, loc: list[Any], errors: list[dict[str, Any]]
) -> None:
    if not isinstance(schema, dict):
        return
    expected = schema.get("type")
    if expected is not None:
        types = expected if isinstance(expected, list) else [expected]
        checks = [_TYPE_CHECKS.get(t) for t in types]
        if not any(check is not None and check(value) for check in checks):
            errors.append(
                _err(loc, "Input should be a valid " + " or ".join(types), f"type_error.{types[0]}")
            )
            return
    if "enum" in schema and value not in schema["enum"]:
        errors.append(_err(loc, f"Input should be one of {schema['enum']!r}", "enum"))
    if "const" in schema and value != schema["const"]:
        errors.append(_err(loc, f"Input should be {schema['const']!r}", "const"))
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(
                _err(
                    loc,
                    f"Input should be greater than or equal to {schema['minimum']}",
                    "greater_than_equal",
                )
            )
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(
                _err(
                    loc,
                    f"Input should be less than or equal to {schema['maximum']}",
                    "less_than_equal",
                )
            )
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            errors.append(
                _err(
                    loc,
                    f"Input should be greater than {schema['exclusiveMinimum']}",
                    "greater_than",
                )
            )
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            errors.append(
                _err(
                    loc,
                    f"Input should be less than {schema['exclusiveMaximum']}",
                    "less_than",
                )
            )
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(
                _err(
                    loc,
                    f"String should have at least {schema['minLength']} character(s)",
                    "string_too_short",
                )
            )
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(
                _err(
                    loc,
                    f"String should have at most {schema['maxLength']} character(s)",
                    "string_too_long",
                )
            )
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(
                _err(
                    loc,
                    f"List should have at least {schema['minItems']} item(s)",
                    "too_short",
                )
            )
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(
                _err(
                    loc,
                    f"List should have at most {schema['maxItems']} item(s)",
                    "too_long",
                )
            )
        items = schema.get("items")
        if isinstance(items, dict):
            for index, item in enumerate(value):
                _check_node(item, items, loc + [index], errors)
    if isinstance(value, dict):
        props = schema.get("properties") or {}
        for name in schema.get("required", ()):
            if name not in value:
                errors.append(_err(loc + [name], "Field required", "missing"))
        for name, subschema in props.items():
            if name in value:
                _check_node(value[name], subschema, loc + [name], errors)
        additional = schema.get("additionalProperties", True)
        for name in value:
            if name in props:
                continue
            if additional is False:
                errors.append(
                    _err(loc + [name], "Extra inputs are not permitted", "extra_forbidden")
                )
            elif isinstance(additional, dict):
                _check_node(value[name], additional, loc + [name], errors)


def validate_tool_args(params: Any, schema: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Check ``params`` against a tool's ``inputSchema``.

    Returns a list of pydantic-shaped errors (``{"loc", "msg", "type"}``),
    empty when the arguments satisfy the schema.  Pure and non-coercing: a
    value of the wrong JSON type is an error, not something to convert.
    """
    errors: list[dict[str, Any]] = []
    _check_node(params, schema, [], errors)
    return errors


class InvalidToolArgsError(ValueError):
    """``action.params`` does not satisfy the tool's declared ``inputSchema``.

    Same wire shape as ``UnknownToolError``: ``code`` is ``-32602`` and
    ``to_error()`` is ``{"code", "message", "data"}`` with ``data.errors``
    the per-field list.  ``retryable`` is False — the same params fail the
    same way on the next attempt.
    """

    code: int = INVALID_ARGS_CODE
    kind: str = "invalid_args"
    retryable: bool = False

    def __init__(self, tool_name: str, errors: Iterable[Mapping[str, Any]]) -> None:
        self.tool_name = tool_name
        self.errors = tuple(dict(e) for e in errors)
        first = self.errors[0] if self.errors else None
        detail = (
            f"{first.get('loc')}: {first.get('msg')}" if first else "no detail"
        )
        super().__init__(
            f"invalid arguments for tool {tool_name!r}: "
            f"{len(self.errors)} error(s), first {detail}"
        )

    def to_error(self) -> dict[str, Any]:
        """The JSON-RPC error object: ``{code, message, data:{tool_name, errors}}``."""
        return {
            "code": self.code,
            "message": str(self),
            "data": {
                "tool_name": self.tool_name,
                "errors": [dict(e) for e in self.errors],
            },
        }


class UnknownToolError(LookupError):
    """No handler serves ``tool_name`` and there is no fallback executor.

    ``code`` is ``-32602`` so a host can lift this into a JSON-RPC error
    without parsing the message; ``to_error()`` is the wire object.
    """

    code: int = TOOL_NOT_FOUND_CODE
    kind: str = "unknown_tool"

    def __init__(self, tool_name: str, known: Iterable[str] = ()) -> None:
        self.tool_name = tool_name
        self.known = tuple(sorted(known))
        message = f"unknown tool: {tool_name!r}"
        if self.known:
            message += f" (known: {', '.join(self.known)})"
        super().__init__(message)

    def to_error(self) -> dict[str, Any]:
        """The JSON-RPC error object: ``{code, message, data}``."""
        return {
            "code": self.code,
            "message": str(self),
            "data": {"tool_name": self.tool_name, "known": list(self.known)},
        }


class ToolDispatcher:
    """A handler per ``tool_name``, with an optional fallback and catalog.

    Args:
        handlers: ``{tool_name: callable(Action) -> Any}``.  Names are the
            declared tool names (``analyze execute fetch report search
            validate write`` or anything the embedder registered).
        fallback: Optional single executor kept for compatibility — used when
            ``tool_name`` has no entry in ``handlers``.  With a fallback an
            unknown name is *not* an error (existing callers keep working);
            without one it is ``UnknownToolError``.
        catalog: Optional ``ToolCatalog`` of declarations.  When given, every
            handler key must be a declared tool name — routing to a tool the
            host never listed is refused at construction.  It is also the
            schema source: ``validate(action)`` checks ``tool_name``'s
            ``inputSchema`` against ``action.params`` before the handler runs.
        validate_args: Validate ``action.params`` against the catalog's
            ``inputSchema`` before a call (DEP-068).  Default True; with no
            catalog there is no schema, so this is a no-op.  A bad call raises
            ``InvalidToolArgsError`` and the handler is not called.
    """

    def __init__(
        self,
        handlers: Mapping[str, Callable[[Action], Any]],
        *,
        fallback: Callable[[Action], Any] | None = None,
        catalog: ToolCatalog | None = None,
        validate_args: bool = True,
    ) -> None:
        cleaned: dict[str, Callable[[Action], Any]] = {}
        for name, handler in handlers.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"handler key must be a non-empty str, got {name!r}")
            if not callable(handler):
                raise TypeError(f"handler for {name!r} is not callable")
            cleaned[name] = handler
        if fallback is not None and not callable(fallback):
            raise TypeError("fallback executor is not callable")
        if catalog is not None:
            undeclared = sorted(n for n in cleaned if n not in catalog)
            if undeclared:
                raise ValueError(
                    "handler(s) for undeclared tool(s): " + ", ".join(undeclared)
                )
        self._handlers = cleaned
        self._fallback = fallback
        self._catalog = catalog
        self._validate_args = bool(validate_args)

    # ── lookup ─────────────────────────────────────────────────

    def handler_for(self, tool_name: str) -> Callable[[Action], Any]:
        """The handler for ``tool_name``; raises ``UnknownToolError``."""
        handler = self._handlers.get(tool_name)
        if handler is not None:
            return handler
        if self._fallback is not None:
            return self._fallback
        raise UnknownToolError(tool_name, self._handlers)

    def resolve(self, action: Action) -> Callable[[Action], Any]:
        """The handler an ``Action`` routes to (reads only ``tool_name``)."""
        return self.handler_for(action.tool_name)

    def validate(self, action: Action) -> None:
        """Check ``action.params`` against the tool's declared ``inputSchema``.

        A no-op when no catalog is attached (no declaration, no contract),
        when the name is absent from the catalog (a fallback route), or when
        ``validate_args`` is False.  Raises ``InvalidToolArgsError`` listing
        every failing field; never coerces.
        """
        if not (self._validate_args and self._catalog is not None):
            return
        spec = self._catalog.get(action.tool_name)
        if spec is None or not spec.input_schema:
            return
        params = getattr(action, "params", None)
        if params is None:
            params = {}
        errors = validate_tool_args(params, spec.input_schema)
        if errors:
            raise InvalidToolArgsError(action.tool_name, errors)

    def dispatch(self, action: Action) -> Any:
        """Route ``action``, validate its arguments, then call the handler once.

        The handler is not called when the arguments do not satisfy the
        declared schema: the call fails as ``InvalidToolArgsError`` first.
        """
        handler = self.resolve(action)
        self.validate(action)
        return handler(action)

    # ── views ──────────────────────────────────────────────────

    def names(self) -> tuple[str, ...]:
        """Handler names, sorted."""
        return tuple(sorted(self._handlers))

    @property
    def has_fallback(self) -> bool:
        return self._fallback is not None

    @property
    def validates_args(self) -> bool:
        """True when a schema will be consulted before a call (DEP-068)."""
        return bool(self._validate_args and self._catalog is not None)

    @property
    def catalog(self) -> ToolCatalog | None:
        return self._catalog

    def covers(self, tool_name: str) -> bool:
        """True when ``tool_name`` has a handler or a fallback exists."""
        return tool_name in self._handlers or self._fallback is not None

    def __len__(self) -> int:
        return len(self._handlers)

    def __contains__(self, tool_name: object) -> bool:
        return tool_name in self._handlers

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())
