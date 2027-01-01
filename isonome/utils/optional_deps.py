"""Lazy access to optional third-party dependencies.

``torch`` is declared under the ``vla`` extra, not as a base dependency.  Any
module that merely *accepts* torch tensors must therefore avoid importing it
at module scope: a top-level import turns every import of that module into a
hard requirement, and the declared install (pydantic / typer / rich / numpy)
cannot import the agent (DEP-044).

The helpers here import on first use and raise a message that names the extra.
"""
from __future__ import annotations

import importlib
from typing import Any

_UNSET = object()
_cache: dict[str, Any] = {}

_HINTS = {
    "torch": (
        "torch is required for this operation but is not installed. "
        "Install it with: pip install 'isonome[vla]' (or: pip install torch)"
    ),
    "pybullet": (
        "pybullet is required for this operation but is not installed. "
        "Install it with: pip install 'isonome[sim]'"
    ),
}


class MissingOptionalDependency(ImportError):
    """An optional dependency was needed at call time and is not installed."""


def _load(name: str) -> Any:
    cached = _cache.get(name)
    if cached is not None:
        return cached
    try:
        module = importlib.import_module(name)
    except ImportError as exc:  # ModuleNotFoundError and its subclasses
        hint = _HINTS.get(name, f"{name} is required for this operation.")
        raise MissingOptionalDependency(hint) from exc
    _cache[name] = module
    return module


def torch() -> Any:
    """Return the ``torch`` module, importing it on first use."""
    return _load("torch")


def pybullet() -> Any:
    """Return the ``pybullet`` module, importing it on first use."""
    return _load("pybullet")
