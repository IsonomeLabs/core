"""Bounded publication contract for the fleet control plane (DEP-017 phase 1).

DEP-017 measured that the fleet surface has no size-capped publication
contract: a ``TensionSnapshot`` serialises to ~1.6 kB per agent and
``FleetTensionView.summary()`` to ~6 kB, while the control-plane literature
publishes a bounded record at 10 Hz (see
``content/robotics/control-plane-data-plane-robotics.md`` §Design sketch,
rules R1-R8).

``AgentDescriptor`` is that contract: a frozen, read-only, size-capped
(<= 512 B serialised) projection of one agent's tension state.  It carries the
axis positions, their deviations from each agent's own set point, optional
slow-mode weights (DEP-013), a tick counter, the age since the agent last
ticked, the pillar attribution of each axis, and a set of flags.  Nothing here
writes to any controller: ``FleetTensionView.from_descriptors`` recomputes the
same aggregates as the snapshot path, and the equivalence is pinned in tests.

Design notes:

- Encoding is a compact binary layout (magic ``IDSC``, version 1), not JSON.
  The ceiling is a *contract*: eight axes with ids totalling ~128 characters
  plus two float64 each leave roughly 300 bytes for everything else, and JSON
  key quoting alone would eat most of that.  Floats are IEEE-754 float64, so a
  snapshot -> descriptor -> snapshot round trip loses nothing beyond the
  single rounding of ``position - deviation``.
- ``to_bytes()`` refuses to publish anything over the ceiling (``ValueError``);
  it never truncates silently.
- Axes are serialised in sorted id order, so two descriptors built from the
  same state in different mapping orders produce identical bytes.
- ``to_snapshot()`` returns a ``DescriptorSnapshot`` — a snapshot-*shaped* read
  view (same ``timestamp`` / ``axes`` / ``agent_id`` attributes that
  ``FleetTensionView`` reads) rather than a pydantic ``TensionSnapshot``.  The
  contract carries neither pole names nor identity policy, and a descriptor
  for an unidentified agent (``agent_id == ""``) must stay legal; the
  reconstructed ``TensionAxis`` objects therefore have empty pole names.
- Per-agent set points are carried only implicitly (``position - deviation``).
  ``FleetTensionView`` recovers them individually; nothing here averages them.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from isonome.types import Pillar, TensionAxis, TensionID, TensionSnapshot, now

__all__ = [
    "DESCRIPTOR_MAGIC",
    "DESCRIPTOR_MAX_BYTES",
    "DESCRIPTOR_VERSION",
    "AgentDescriptor",
    "DescriptorSnapshot",
]

#: Magic prefix of the serialised layout.
DESCRIPTOR_MAGIC = b"IDSC"
#: Layout version — bump on any field/layout change.
DESCRIPTOR_VERSION = 1
#: Hard serialisation ceiling: nothing larger than this may be published.
DESCRIPTOR_MAX_BYTES = 512

#: Per-axis pillar attribution; 255 means "not carried".
_PILLAR_CODES: dict[Pillar, int] = {
    Pillar.COGNITION: 0,
    Pillar.PRAXIS: 1,
    Pillar.MNEME: 2,
}
_PILLAR_BY_CODE: dict[int, Pillar] = {code: p for p, code in _PILLAR_CODES.items()}
_NO_PILLAR = 255

#: Longest single flag string the contract will carry.
_MAX_FLAG_BYTES = 64


def _utf8_len(text: str, what: str) -> int:
    try:
        return len(text.encode("utf-8"))
    except UnicodeEncodeError as exc:  # lone surrogates, etc.
        raise ValueError(f"{what} is not UTF-8 encodable") from exc


def _clamp_position(value: float) -> float:
    """Clamp a reconstructed default to the axis domain (absorbs 1-ulp drift)."""
    return max(-1.0, min(1.0, value))


@dataclass(frozen=True)
class DescriptorSnapshot:
    """Snapshot-shaped read view over one ``AgentDescriptor``.

    Mirrors the attributes ``FleetTensionView`` reads from a
    ``TensionSnapshot`` (``timestamp``, ``axes``, ``agent_id``) without
    pretending to be one: pole names are not part of the contract and
    ``agent_id`` is a plain string (``None`` when unidentified).
    """

    timestamp: datetime
    axes: tuple[TensionAxis, ...]
    agent_id: str | None
    trigger: str | None = "fleet_descriptor"
    tick: int | None = None


@dataclass(frozen=True)
class AgentDescriptor:
    """Bounded publication contract for the fleet control plane.

    Ceiling: ``DESCRIPTOR_MAX_BYTES`` (512 B) serialised.  Read-only by
    construction: no method mutates the descriptor or any engine state.

    Args:
        agent_id: Agent identity string; ``""`` means unidentified (labelled
            ``unidentified-N`` by the fleet view, exactly like a snapshot with
            no ``agent_id``).
        tick: Agent tick counter at publication.
        positions: Per-axis position, finite and within [-1.0, 1.0].
        deviations: Per-axis ``position - default_position``; must cover the
            same axis ids as ``positions``.
        anchor_age_s: Seconds since the agent last completed per-tick
            maintenance (liveness of the pull path).  Finite, >= 0.
        slow_weights: Optional per-axis slow-mode weights (DEP-013), finite
            and >= 0, keys a subset of ``positions``.  Carried by the contract
            but *not* applied by ``FleetTensionView`` — weights are an explicit
            argument of the view.
        flags: Free-form markers (e.g. ``stale``, ``unbound``,
            ``over_budget``).  Sorted on the wire.
        timestamp: Publication time; naive timestamps round-trip as naive.
        pillars: Optional per-axis pillar attribution, keys a subset of
            ``positions``.
    """

    agent_id: str
    tick: int
    positions: Mapping[TensionID, float]
    deviations: Mapping[TensionID, float]
    anchor_age_s: float = 0.0
    slow_weights: Mapping[TensionID, float] | None = None
    flags: frozenset[str] = frozenset()
    timestamp: datetime = field(default_factory=now)
    pillars: Mapping[TensionID, Pillar] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.agent_id, str):
            raise TypeError("agent_id must be a str ('') for unidentified")
        if not isinstance(self.timestamp, datetime):
            raise TypeError("timestamp must be a datetime")
        if isinstance(self.tick, bool) or not isinstance(self.tick, int):
            raise TypeError("tick must be an int")
        if self.tick < 0:
            raise ValueError("tick must be >= 0")
        if not math.isfinite(self.anchor_age_s) or self.anchor_age_s < 0.0:
            raise ValueError("anchor_age_s must be finite and >= 0.0")
        if len(self.positions) > 255:
            raise ValueError("a descriptor carries at most 255 axes")
        if set(self.deviations) != set(self.positions):
            raise ValueError("deviations must cover exactly the same axes as positions")
        for axis_id, position in self.positions.items():
            if not isinstance(axis_id, str) or axis_id == "":
                raise ValueError("axis ids must be non-empty strings")
            if _utf8_len(axis_id, f"axis id {axis_id!r}") > 255:
                raise ValueError(f"axis id {axis_id!r} is longer than 255 bytes")
            if not math.isfinite(position) or not -1.0 <= position <= 1.0:
                raise ValueError(
                    f"position for axis {axis_id!r} must be finite and within [-1, 1]"
                )
            deviation = self.deviations[axis_id]
            if not math.isfinite(deviation):
                raise ValueError(f"deviation for axis {axis_id!r} must be finite")
            if abs(position - deviation) > 1.0 + 1e-12:
                raise ValueError(
                    f"deviation for axis {axis_id!r} puts the default outside [-1, 1]"
                )
        if self.slow_weights is not None:
            unknown = set(self.slow_weights) - set(self.positions)
            if unknown:
                raise ValueError(
                    f"slow_weights references unknown axes: {sorted(unknown)}"
                )
            for axis_id, weight in self.slow_weights.items():
                if not math.isfinite(weight) or weight < 0.0:
                    raise ValueError(
                        f"slow weight for axis {axis_id!r} must be finite and >= 0"
                    )
        if self.pillars is not None:
            unknown = set(self.pillars) - set(self.positions)
            if unknown:
                raise ValueError(f"pillars references unknown axes: {sorted(unknown)}")
            for axis_id, pillar in self.pillars.items():
                if not isinstance(pillar, Pillar):
                    raise TypeError(
                        f"pillar for axis {axis_id!r} must be a Pillar, "
                        f"got {type(pillar).__name__}"
                    )
        flags = frozenset(self.flags)
        for flag in flags:
            if not isinstance(flag, str) or flag == "":
                raise ValueError("flags must be non-empty strings")
            if _utf8_len(flag, f"flag {flag!r}") > _MAX_FLAG_BYTES:
                raise ValueError(
                    f"flag {flag!r} is longer than {_MAX_FLAG_BYTES} bytes"
                )
        if len(flags) > 255:
            raise ValueError("a descriptor carries at most 255 flags")
        object.__setattr__(self, "flags", flags)
        if len(self.agent_id.encode("utf-8")) > 65535:  # pragma: no cover
            raise ValueError("agent_id is longer than 65535 bytes")

    # ── construction ────────────────────────────────────────────────

    @classmethod
    def from_snapshot(
        cls,
        snapshot: TensionSnapshot,
        *,
        tick: int = 0,
        anchor_age_s: float = 0.0,
        slow_weights: Mapping[TensionID, float] | None = None,
        flags: frozenset[str] | set[str] = frozenset(),
    ) -> AgentDescriptor:
        """Project a ``TensionSnapshot`` onto the bounded contract (pure read)."""
        raw_id = snapshot.agent_id
        return cls(
            agent_id="" if raw_id is None else str(raw_id),
            tick=int(tick),
            positions={a.id: float(a.position) for a in snapshot.axes},
            deviations={
                a.id: float(a.position - a.default_position) for a in snapshot.axes
            },
            anchor_age_s=float(anchor_age_s),
            slow_weights=slow_weights,
            flags=frozenset(flags),
            timestamp=snapshot.timestamp,
            pillars={a.id: a.pillar for a in snapshot.axes},
        )

    @classmethod
    def from_agent(
        cls,
        agent: Any,
        *,
        anchor_age_s: float | None = None,
        slow_weights: Mapping[TensionID, float] | None = None,
        flags: frozenset[str] | set[str] = frozenset(),
    ) -> AgentDescriptor:
        """Publish one agent's current tension state as a descriptor (pure read).

        ``anchor_age_s`` defaults to the wall-clock gap since the agent last
        ticked (``agent.state.last_active``).  Unlike
        ``FleetTensionView.from_agents``, which silently skips an agent with no
        engine, an agent that exposes no ``engine.snapshot()`` raises
        ``ValueError`` — publishing nothing is not the same as publishing.
        """
        engine = getattr(agent, "engine", None)
        if engine is None or not hasattr(engine, "snapshot"):
            raise ValueError("agent exposes no equilibrium engine")
        identity = getattr(agent, "identity", None)
        agent_id = getattr(identity, "id", None)
        snapshot = engine.snapshot(
            agent_id=str(agent_id) if agent_id is not None else None,
            trigger="agent_descriptor",
        )
        if anchor_age_s is None:
            last_active = getattr(getattr(agent, "state", None), "last_active", None)
            if last_active is None:
                anchor_age_s = 0.0
            else:
                reference = last_active
                if reference.tzinfo is None:
                    reference = reference.replace(tzinfo=UTC)
                anchor_age_s = max(0.0, (now() - reference).total_seconds())
        tick = getattr(agent, "tick_count", 0)
        return cls.from_snapshot(
            snapshot,
            tick=int(tick) if isinstance(tick, int) else 0,
            anchor_age_s=float(anchor_age_s),
            slow_weights=slow_weights,
            flags=flags,
        )

    # ── projections ─────────────────────────────────────────────────

    @property
    def axis_ids(self) -> tuple[TensionID, ...]:
        """Axis ids in canonical (sorted) order — the serialisation order."""
        return tuple(sorted(self.positions))

    def default_position(self, axis_id: TensionID) -> float:
        """The per-axis set point recovered as ``position - deviation``."""
        return _clamp_position(
            float(self.positions[axis_id] - self.deviations[axis_id])
        )

    def to_snapshot(self) -> DescriptorSnapshot:
        """Snapshot-shaped read view for ``FleetTensionView``.

        Reconstructs each ``TensionAxis`` with ``position``, the recovered
        ``default_position`` and the carried pillar (``COGNITION`` when no
        pillar was published).  Pole names are not part of the contract and
        come back as empty strings.  ``tick`` is carried through so a
        descriptor-built fleet view reports the same cut as one built from
        agents (DEP-026).
        """
        pillars = self.pillars or {}
        axes = tuple(
            TensionAxis(
                id=axis_id,
                pillar=pillars.get(axis_id, Pillar.COGNITION),
                pole_left="",
                pole_right="",
                position=float(self.positions[axis_id]),
                default_position=self.default_position(axis_id),
            )
            for axis_id in self.axis_ids
        )
        return DescriptorSnapshot(
            timestamp=self.timestamp,
            axes=axes,
            agent_id=self.agent_id if self.agent_id else None,
            tick=int(self.tick),
        )

    # ── bounded wire format ─────────────────────────────────────────

    def to_bytes(self) -> bytes:
        """Serialise to the compact layout, refusing anything over the ceiling."""
        buf = bytearray()
        buf += DESCRIPTOR_MAGIC
        buf.append(DESCRIPTOR_VERSION)
        _write_str16(buf, self.agent_id)
        buf += struct.pack(">q", int(self.tick))
        aware = self.timestamp.tzinfo is not None
        buf.append(1 if aware else 0)
        stamp = self.timestamp if aware else self.timestamp.replace(tzinfo=UTC)
        buf += struct.pack(">d", stamp.timestamp())
        buf += struct.pack(">d", float(self.anchor_age_s))

        ids = self.axis_ids
        buf.append(len(ids))
        pillars = self.pillars or {}
        for axis_id in ids:
            _write_str8(buf, axis_id)
            pillar = pillars.get(axis_id)
            buf.append(_NO_PILLAR if pillar is None else _PILLAR_CODES[pillar])
            buf += struct.pack(">d", float(self.positions[axis_id]))
            buf += struct.pack(">d", float(self.deviations[axis_id]))

        if self.slow_weights is None:
            buf.append(0)
        else:
            buf.append(1)
            for axis_id in ids:
                if axis_id in self.slow_weights:
                    buf.append(1)
                    buf += struct.pack(">d", float(self.slow_weights[axis_id]))
                else:
                    buf.append(0)

        ordered_flags = sorted(self.flags)
        buf.append(len(ordered_flags))
        for flag in ordered_flags:
            _write_str8(buf, flag)

        if len(buf) > DESCRIPTOR_MAX_BYTES:
            raise ValueError(
                f"agent descriptor serialises to {len(buf)} bytes, over the "
                f"{DESCRIPTOR_MAX_BYTES}-byte publication ceiling"
            )
        return bytes(buf)

    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview) -> AgentDescriptor:
        """Parse the compact layout; raises ``ValueError`` on any invalid input."""
        raw = bytes(data)
        if len(raw) > DESCRIPTOR_MAX_BYTES:
            raise ValueError(
                f"agent descriptor is {len(raw)} bytes, over the "
                f"{DESCRIPTOR_MAX_BYTES}-byte publication ceiling"
            )
        if raw[: len(DESCRIPTOR_MAGIC)] != DESCRIPTOR_MAGIC:
            raise ValueError("not an agent descriptor (bad magic)")
        reader = _Reader(raw, len(DESCRIPTOR_MAGIC))
        version = reader.u8()
        if version != DESCRIPTOR_VERSION:
            raise ValueError(f"unsupported agent descriptor version {version}")

        agent_id = reader.str16()
        tick = reader.i64()
        aware = reader.u8()
        if aware not in (0, 1):
            raise ValueError(f"invalid timestamp tz flag {aware}")
        stamp_epoch = reader.f64()
        try:
            timestamp = datetime.fromtimestamp(stamp_epoch, tz=UTC)
        except (OverflowError, OSError, ValueError) as exc:
            raise ValueError("agent descriptor timestamp is out of range") from exc
        if aware == 0:
            timestamp = timestamp.replace(tzinfo=None)
        anchor_age_s = reader.f64()

        n_axes = reader.u8()
        positions: dict[TensionID, float] = {}
        deviations: dict[TensionID, float] = {}
        pillars: dict[TensionID, Pillar] = {}
        for _ in range(n_axes):
            axis_id = reader.str8(as_id=True)
            if axis_id in positions:
                raise ValueError(f"duplicate axis id {axis_id!r}")
            code = reader.u8()
            position = reader.f64()
            deviation = reader.f64()
            positions[axis_id] = position
            deviations[axis_id] = deviation
            if code == _NO_PILLAR:
                continue
            pillar = _PILLAR_BY_CODE.get(code)
            if pillar is None:
                raise ValueError(f"unknown pillar code {code}")
            pillars[axis_id] = pillar

        weights_flag = reader.u8()
        slow_weights: dict[TensionID, float] | None = None
        if weights_flag == 1:
            slow_weights = {}
            for axis_id in positions:
                if reader.u8():
                    slow_weights[axis_id] = reader.f64()
        elif weights_flag != 0:
            raise ValueError(f"invalid slow-weights flag {weights_flag}")

        n_flags = reader.u8()
        flags: set[str] = set()
        for _ in range(n_flags):
            flags.add(reader.str8())
        if not reader.at_end:
            raise ValueError("trailing bytes after agent descriptor")

        return cls(
            agent_id=agent_id,
            tick=tick,
            positions=positions,
            deviations=deviations,
            anchor_age_s=anchor_age_s,
            slow_weights=slow_weights,
            flags=frozenset(flags),
            timestamp=timestamp,
            pillars=pillars or None,
        )


def _write_str8(buf: bytearray, text: str) -> None:
    encoded = text.encode("utf-8")
    if len(encoded) > 255:
        raise ValueError(f"{text!r} is longer than 255 bytes")
    buf.append(len(encoded))
    buf += encoded


def _write_str16(buf: bytearray, text: str) -> None:
    encoded = text.encode("utf-8")
    if len(encoded) > 65535:
        raise ValueError("agent_id is longer than 65535 bytes")
    buf += struct.pack(">H", len(encoded))
    buf += encoded


class _Reader:
    """Bounds-checked cursor over the descriptor layout."""

    def __init__(self, data: bytes, start: int = 0) -> None:
        self._data = data
        self._pos = start

    @property
    def at_end(self) -> bool:
        return self._pos == len(self._data)

    def _take(self, n: int) -> bytes:
        end = self._pos + n
        if end > len(self._data):
            raise ValueError("truncated agent descriptor")
        chunk = self._data[self._pos : end]
        self._pos = end
        return chunk

    def u8(self) -> int:
        return self._take(1)[0]

    def str8(self, *, as_id: bool = False) -> str:
        length = self.u8()
        try:
            text = self._take(length).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("agent descriptor field is not valid UTF-8") from exc
        if as_id and text == "":
            raise ValueError("empty axis id in agent descriptor")
        return text

    def str16(self) -> str:
        length = struct.unpack(">H", self._take(2))[0]
        try:
            return self._take(length).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("agent descriptor field is not valid UTF-8") from exc

    def i64(self) -> int:
        return int(struct.unpack(">q", self._take(8))[0])

    def f64(self) -> float:
        return float(struct.unpack(">d", self._take(8))[0])
