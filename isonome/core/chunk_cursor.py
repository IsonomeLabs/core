"""ChunkCursor — play an interpolated command stream one command per tick.

The cursor is the join between a policy chunk (low frequency, many waypoints)
and the control loop (high frequency, one command per tick).  ``ReflexLayer``
interpolates a chunk into an ``n * ratio`` stream; the cursor holds that stream
and returns exactly one command per call, so the stream is computed once per
chunk instead of once per tick (DEP-073).

No torch dependency: the cursor stores whatever command objects it is handed.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


class ChunkCursor:
    """A position in an interpolated command stream.

    ``load(chunk)`` arms the cursor with a freshly interpolated stream.
    ``next()`` returns the next command; when the cursor is exhausted a new
    chunk offered to ``next(chunk)`` is loaded and its first command returned.
    A chunk offered while the cursor is mid-stream is ignored — the current
    chunk is played to its end before a new one replaces it.
    """

    def __init__(self) -> None:
        self._commands: list[Any] = []
        self._index = 0

    def load(self, commands: Sequence[Any]) -> int:
        """Arm the cursor with a stream; returns the number of commands loaded."""
        self._commands = list(commands)
        self._index = 0
        return len(self._commands)

    def next(self, chunk: Sequence[Any] | None = None) -> Any:
        """Return the next command, loading ``chunk`` only when exhausted.

        Returns ``None`` when the cursor is exhausted and no chunk is offered.
        """
        if self._index >= len(self._commands):
            if not chunk:
                self._commands = []
                self._index = 0
                return None
            self.load(chunk)
        command = self._commands[self._index]
        self._index += 1
        return command

    def reset(self) -> None:
        """Drop the current stream (the next ``next()`` needs a chunk)."""
        self._commands = []
        self._index = 0

    @property
    def remaining(self) -> int:
        """Commands left in the current stream."""
        return max(0, len(self._commands) - self._index)

    @property
    def position(self) -> int:
        """Index of the next command in the current stream."""
        return self._index

    @property
    def chunk_length(self) -> int:
        """Length of the stream the cursor was last loaded with."""
        return len(self._commands)

    @property
    def exhausted(self) -> bool:
        """True when there is no command left to play."""
        return self.remaining == 0

    def __len__(self) -> int:
        return self.remaining

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"ChunkCursor(position={self._index}, chunk_length={len(self._commands)})"
        )
