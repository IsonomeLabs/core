"""Deprecated shim — ``ReflexWatchdog`` now lives in ``isonome.core.safety``.

Kept so existing imports keep resolving; the class, its stop command and the
budget it reads are all in ``isonome.core.safety`` (DEP-075: a deadline device
belongs in core, armed around the reflex work by ``Agent.tick``).
"""
from __future__ import annotations

import warnings

from isonome.core.safety import ReflexWatchdog

warnings.warn(
    "isonome.safety.reflex_watchdog is deprecated in v0.2. "
    "Use isonome.core.safety.ReflexWatchdog instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["ReflexWatchdog"]
