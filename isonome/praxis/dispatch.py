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

What is deliberately absent, and stays absent until its own change:

  * no argument validation — the dispatcher routes, it does not read
    ``ToolSpec.input_schema`` (the second half of DEP-063; a call with a
    malformed ``params`` still reaches the handler);
  * no risk derivation (DEP-064) — ``annotations`` are declared, not read;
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
    "TOOL_NOT_FOUND_CODE",
    "ToolDispatcher",
    "UnknownToolError",
]

#: JSON-RPC 2.0 "Invalid params" — the code MCP maps an unknown tool to.
TOOL_NOT_FOUND_CODE = -32602


class UnknownToolError(LookupError):
    """No handler serves ``tool_name`` and there is no fallback executor.

    ``code`` is ``-32602`` so a host can lift this into a JSON-RPC error
    without parsing the message; ``to_error()`` is the wire object.
    """

    code: int = TOOL_NOT_FOUND_CODE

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
            host never listed is refused at construction.
    """

    def __init__(
        self,
        handlers: Mapping[str, Callable[[Action], Any]],
        *,
        fallback: Callable[[Action], Any] | None = None,
        catalog: ToolCatalog | None = None,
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

    def dispatch(self, action: Action) -> Any:
        """Route ``action`` and call its handler exactly once."""
        return self.resolve(action)(action)

    # ── views ──────────────────────────────────────────────────

    def names(self) -> tuple[str, ...]:
        """Handler names, sorted."""
        return tuple(sorted(self._handlers))

    @property
    def has_fallback(self) -> bool:
        return self._fallback is not None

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
