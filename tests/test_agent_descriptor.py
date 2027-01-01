"""Tests for the bounded fleet control-plane descriptor (DEP-017 phase 1).

``AgentDescriptor`` is the size-capped publication contract: <= 512 B
serialised, read-only, and projected onto the same aggregate path as a
``TensionSnapshot``.  These tests pin:

- the ceiling: a descriptor for an agent with the eight default axes fits,
  an oversized one is refused rather than truncated, and parsing never
  accepts more than the ceiling;
- lossless round trips: bytes -> descriptor -> bytes is identical, axis order
  does not change the encoding, naive and aware timestamps both survive;
- validation: the descriptor cannot be constructed into a state the fleet
  view would have to guess about;
- equivalence: ``FleetTensionView.from_descriptors`` agrees with
  ``FleetTensionView.from_agents`` on the same agents, across weighted and
  unweighted configurations (the loop the DEP-011 dashboard pin left open).
"""

from __future__ import annotations

import math
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.equilibrium import (
    DESCRIPTOR_MAX_BYTES,
    AgentDescriptor,
    DescriptorSnapshot,
    FleetTensionView,
)
from isonome.equilibrium import descriptor as descriptor_module
from isonome.mneme.pillar import MnemePillar
from isonome.types import Feedback, Pillar, TensionAxis, TensionSnapshot

AX = "explore_exploit"
AX2 = "shallow_deep"

T0 = datetime(2026, 12, 31, 12, 0, 0, tzinfo=UTC)


# ── Helpers ───────────────────────────────────────────────────────


def make_snapshot(
    agent_id: uuid.UUID | None,
    positions: dict[str, float],
    defaults: dict[str, float] | None = None,
    pillars: dict[str, Pillar] | None = None,
    timestamp: datetime | None = None,
    tick: int | None = None,
) -> TensionSnapshot:
    defaults = defaults or {}
    pillars = pillars or {}
    axes = frozenset(
        TensionAxis(
            id=axis_id,
            pillar=pillars.get(axis_id, Pillar.COGNITION),
            pole_left="left",
            pole_right="right",
            position=position,
            default_position=defaults.get(axis_id, 0.0),
        )
        for axis_id, position in positions.items()
    )
    return TensionSnapshot(
        axes=axes,
        agent_id=agent_id,
        timestamp=timestamp or T0,
        tick=tick,
    )


def make_descriptor(
    agent_id: str = "agent-1",
    positions: dict[str, float] | None = None,
    deviations: dict[str, float] | None = None,
    *,
    tick: int = 7,
    anchor_age_s: float = 0.25,
    slow_weights: dict[str, float] | None = None,
    flags: frozenset[str] = frozenset(),
    timestamp: datetime = T0,
    pillars: dict[str, Pillar] | None = None,
) -> AgentDescriptor:
    positions = positions if positions is not None else {AX: 0.4, AX2: -0.3}
    deviations = deviations if deviations is not None else {AX: 0.4, AX2: -0.3}
    return AgentDescriptor(
        agent_id=agent_id,
        tick=tick,
        positions=positions,
        deviations=deviations,
        anchor_age_s=anchor_age_s,
        slow_weights=slow_weights,
        flags=flags,
        timestamp=timestamp,
        pillars=pillars,
    )


def make_agents(n: int = 3) -> list[IsonomeAgent]:
    agents = [
        IsonomeAgent(
            name=f"fleet-{i}",
            cognition=CognitionPillar(name=f"cognition-{i}"),
            mneme=MnemePillar(name=f"mneme-{i}"),
        )
        for i in range(n)
    ]
    for i, agent in enumerate(agents):
        agent.start()
        for _ in range(2 + i):
            agent.tick()
        agent.engine.apply_feedback(
            Feedback(
                source=Pillar.COGNITION,
                tension_axis_id=AX,
                signal=-0.6 + 0.4 * i,
                confidence=0.8,
                reason="descriptor equivalence probe",
            )
        )
        agent.engine.apply_feedback(
            Feedback(
                source=Pillar.MNEME,
                tension_axis_id=AX2,
                signal=0.5 - 0.2 * i,
                confidence=0.6,
                reason="descriptor equivalence probe",
            )
        )
    return agents


def assert_close(a: object, b: object, path: str = "", tol: float = 1e-12) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        assert set(a) == set(b), f"{path}: keys differ {set(a) ^ set(b)}"
        for key in a:
            assert_close(a[key], b[key], f"{path}.{key}", tol)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        assert len(a) == len(b), f"{path}: length differs"
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            assert_close(x, y, f"{path}[{i}]", tol)
    elif isinstance(a, float) and isinstance(b, float):
        assert math.isclose(a, b, rel_tol=0.0, abs_tol=tol), f"{path}: {a} != {b}"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


# ── The contract: size ceiling ────────────────────────────────────


def test_eight_axis_descriptor_fits_the_ceiling() -> None:
    """A full 8-axis descriptor with weights and flags fits in 512 B."""
    agent = make_agents(1)[0]
    snapshot = agent.engine.snapshot(agent_id=str(agent.identity.id))
    weights = {axis.id: 1.0 / len(snapshot.axes) for axis in snapshot.axes}
    descriptor = AgentDescriptor.from_snapshot(
        snapshot,
        tick=agent.tick_count,
        anchor_age_s=0.01,
        slow_weights=weights,
        flags=frozenset({"over_budget", "stale"}),
    )
    payload = descriptor.to_bytes()
    assert len(payload) <= DESCRIPTOR_MAX_BYTES
    # Not vacuous: the payload actually carries all eight axes and the weights.
    assert len(descriptor.positions) == 8
    assert AgentDescriptor.from_bytes(payload) == descriptor


def test_size_grows_with_slow_weights_but_stays_bounded() -> None:
    plain = make_descriptor()
    weighted = make_descriptor(slow_weights={AX: 0.25, AX2: 0.75})
    assert len(weighted.to_bytes()) > len(plain.to_bytes())
    assert len(weighted.to_bytes()) <= DESCRIPTOR_MAX_BYTES


def test_oversized_descriptor_is_refused_not_truncated() -> None:
    with pytest.raises(ValueError, match="publication ceiling"):
        make_descriptor(agent_id="a" * 450).to_bytes()


def test_from_bytes_rejects_anything_over_the_ceiling() -> None:
    payload = make_descriptor().to_bytes()
    oversized = payload + b"\x00" * (DESCRIPTOR_MAX_BYTES - len(payload) + 1)
    with pytest.raises(ValueError, match="publication ceiling"):
        AgentDescriptor.from_bytes(oversized)


# ── Round trip ────────────────────────────────────────────────────


def test_round_trip_preserves_every_field() -> None:
    descriptor = make_descriptor(
        agent_id=str(uuid.uuid4()),
        positions={AX: 0.123456789, AX2: -0.987654321},
        deviations={AX: 0.023456789, AX2: 0.012345679},
        tick=1234,
        anchor_age_s=1.5,
        slow_weights={AX: 0.25},
        flags=frozenset({"stale", "custom-flag"}),
        pillars={AX: Pillar.PRAXIS},
    )
    payload = descriptor.to_bytes()
    assert AgentDescriptor.from_bytes(payload) == descriptor
    assert AgentDescriptor.from_bytes(payload).to_bytes() == payload


def test_axis_insertion_order_does_not_change_bytes() -> None:
    a = make_descriptor(positions={AX: 0.4, AX2: -0.3}, deviations={AX: 0.4, AX2: -0.3})
    b = make_descriptor(positions={AX2: -0.3, AX: 0.4}, deviations={AX2: -0.3, AX: 0.4})
    assert a.to_bytes() == b.to_bytes()


def test_naive_timestamp_round_trips_as_naive() -> None:
    naive = datetime(2026, 12, 31, 12, 0, 0)
    descriptor = make_descriptor(timestamp=naive)
    restored = AgentDescriptor.from_bytes(descriptor.to_bytes())
    assert restored.timestamp == naive
    assert restored.timestamp.tzinfo is None


def test_aware_timestamp_round_trips_in_utc() -> None:
    offset = datetime(2026, 12, 31, 14, 0, 0, tzinfo=UTC).astimezone(UTC) - timedelta(
        hours=2
    )
    assert offset.tzinfo is not None
    descriptor = make_descriptor(timestamp=offset)
    restored = AgentDescriptor.from_bytes(descriptor.to_bytes())
    assert restored.timestamp == offset
    assert restored.timestamp.utcoffset() == timedelta(0)


def test_unidentified_agent_stays_unidentified() -> None:
    descriptor = make_descriptor(agent_id="")
    restored = AgentDescriptor.from_bytes(descriptor.to_bytes())
    assert restored.agent_id == ""
    view = FleetTensionView.from_descriptors([restored])
    assert view.labels() == ["unidentified-0"]
    assert view.reciprocal()["unidentified_snapshots"] == 1


# ── Parsing is strict ─────────────────────────────────────────────


def test_from_bytes_rejects_bad_magic() -> None:
    magic = descriptor_module.DESCRIPTOR_MAGIC
    payload = b"XXXX" + make_descriptor().to_bytes()[len(magic) :]
    with pytest.raises(ValueError, match="bad magic"):
        AgentDescriptor.from_bytes(payload)


def test_from_bytes_rejects_unknown_version() -> None:
    base = make_descriptor().to_bytes()
    tampered = bytearray(base)
    tampered[len(descriptor_module.DESCRIPTOR_MAGIC)] = (
        descriptor_module.DESCRIPTOR_VERSION + 1
    )
    with pytest.raises(ValueError, match="unsupported agent descriptor version"):
        AgentDescriptor.from_bytes(bytes(tampered))


def test_from_bytes_rejects_truncation() -> None:
    payload = make_descriptor().to_bytes()
    for cut in range(1, len(payload)):
        with pytest.raises(ValueError):
            AgentDescriptor.from_bytes(payload[:cut])


def test_from_bytes_rejects_trailing_bytes() -> None:
    payload = make_descriptor().to_bytes()
    with pytest.raises(ValueError, match="trailing bytes"):
        AgentDescriptor.from_bytes(payload + b"\x00")


# ── Validation ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"positions": {AX: 1.5}, "deviations": {AX: 1.5}}, "within \\[-1, 1\\]"),
        ({"positions": {AX: float("nan")}, "deviations": {AX: 0.0}}, "finite"),
        ({"positions": {AX: 0.5}, "deviations": {}}, "same axes as positions"),
        (
            {"positions": {AX: 0.5}, "deviations": {AX: float("inf")}},
            "deviation for axis",
        ),
        ({"positions": {AX: 1.0}, "deviations": {AX: 2.1}}, "default outside"),
        ({"positions": {"": 0.1}, "deviations": {"": 0.1}}, "non-empty strings"),
        ({"tick": -1}, "tick must be >= 0"),
        ({"anchor_age_s": -0.1}, "anchor_age_s"),
        ({"anchor_age_s": float("nan")}, "anchor_age_s"),
        ({"slow_weights": {"nope": 1.0}}, "unknown axes"),
        ({"slow_weights": {AX: -1.0}}, "finite and >= 0"),
        ({"slow_weights": {AX: float("nan")}}, "finite and >= 0"),
        ({"flags": frozenset({""})}, "non-empty strings"),
        ({"pillars": {"nope": Pillar.MNEME}}, "unknown axes"),
    ],
)
def test_invalid_descriptors_are_rejected(
    kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        make_descriptor(**kwargs)  # type: ignore[arg-type]


def test_non_string_agent_id_is_rejected() -> None:
    with pytest.raises(TypeError, match="agent_id"):
        make_descriptor(agent_id=None)  # type: ignore[arg-type]


def test_tick_bool_is_rejected() -> None:
    with pytest.raises(TypeError, match="tick"):
        make_descriptor(tick=True)


# ── Projection to the fleet view ──────────────────────────────────


def test_snapshot_projection_recovers_defaults_and_pillars() -> None:
    snapshot = make_snapshot(
        uuid.uuid4(),
        positions={AX: 0.6, AX2: -0.4},
        defaults={AX: 0.1, AX2: -0.1},
        pillars={AX: Pillar.PRAXIS, AX2: Pillar.MNEME},
    )
    descriptor = AgentDescriptor.from_snapshot(snapshot, tick=3)
    projected = descriptor.to_snapshot()
    assert isinstance(projected, DescriptorSnapshot)
    axes = {a.id: a for a in projected.axes}
    assert axes[AX].default_position == pytest.approx(0.1)
    assert axes[AX2].default_position == pytest.approx(-0.1)
    assert axes[AX].pillar == Pillar.PRAXIS
    assert axes[AX2].pillar == Pillar.MNEME
    # Pole names are outside the contract and come back empty.
    assert axes[AX].pole_left == axes[AX].pole_right == ""


def test_projection_survives_serialisation() -> None:
    snapshot = make_snapshot(
        uuid.uuid4(),
        positions={AX: 0.6, AX2: -0.4},
        defaults={AX: 0.1, AX2: -0.1},
        pillars={AX: Pillar.PRAXIS},
    )
    descriptor = AgentDescriptor.from_snapshot(snapshot, tick=3)
    restored = AgentDescriptor.from_bytes(descriptor.to_bytes())
    assert restored.to_snapshot() == descriptor.to_snapshot()


def test_from_descriptors_matches_from_agents_aggregates() -> None:
    """The descriptor path is the snapshot path, pinned value-by-value."""
    agents = make_agents(3)
    descriptors = [AgentDescriptor.from_agent(agent) for agent in agents]
    weights = {AX: 1.0, AX2: 2.0}

    for kwargs in (
        {},
        {"coupling_w": 0.25, "envelope": 0.8},
        {"envelope": 0.5, "axis_weights": weights},
        {"coupling_w": 0.1, "envelope": 0.6, "axis_weights": {AX: 0.0, AX2: 1.0}},
    ):
        snap_view = FleetTensionView.from_agents(agents, **kwargs)
        desc_view = FleetTensionView.from_descriptors(descriptors, **kwargs)
        assert_close(desc_view.summary(), snap_view.summary())
        assert desc_view.labels() == snap_view.labels()
        assert desc_view.axes() == snap_view.axes()
        assert desc_view.reciprocal() == snap_view.reciprocal()
        for label in snap_view.labels():
            assert_close(
                desc_view.coupled_drive(label),
                snap_view.coupled_drive(label),
            )


def test_from_descriptors_matches_from_agents_when_axes_hidden() -> None:
    """Partial descriptor coverage (missing axes on one member) agrees too."""
    agents = make_agents(2)
    full = [AgentDescriptor.from_agent(agent) for agent in agents]
    partial = AgentDescriptor(
        agent_id=full[1].agent_id,
        tick=full[1].tick,
        positions={AX: 0.2},
        deviations={AX: 0.2},
        timestamp=full[1].timestamp,
    )
    snapshots = [
        agents[0].engine.snapshot(
            agent_id=str(agents[0].identity.id), tick=agents[0].tick_count
        ),
        make_snapshot(
            agents[1].identity.id,
            positions={AX: 0.2},
            defaults={AX: 0.0},
            tick=agents[1].tick_count,
        ),
    ]
    snap_view = FleetTensionView(
        snapshots=tuple(snapshots), envelope=0.9, axis_weights={AX: 1.0}
    )
    desc_view = FleetTensionView.from_descriptors(
        [full[0], partial], envelope=0.9, axis_weights={AX: 1.0}
    )
    assert_close(desc_view.summary(), snap_view.summary())


def test_slow_weights_are_carried_but_not_applied() -> None:
    """Carrying slow weights must not change which axes are selected."""
    plain = [make_descriptor(agent_id="a", positions={AX: 0.4}, deviations={AX: 0.4})]
    weighted = [
        make_descriptor(
            agent_id="a",
            positions={AX: 0.4},
            deviations={AX: 0.4},
            slow_weights={AX: 5.0},
        )
    ]
    v_plain = FleetTensionView.from_descriptors(plain)
    v_weighted = FleetTensionView.from_descriptors(weighted)
    assert v_plain.summary()["weights_source"] == "uniform_default"
    assert v_weighted.summary()["weights_source"] == "uniform_default"
    assert v_plain.weighted_deviation() == v_weighted.weighted_deviation()
    assert v_weighted.summary()["plain_mean_equivalent"] is True


def test_aged_drops_stale_descriptor_members() -> None:
    fresh = make_descriptor(agent_id="fresh", timestamp=T0)
    stale = make_descriptor(agent_id="stale", timestamp=T0 - timedelta(seconds=30))
    view = FleetTensionView.from_descriptors([fresh, stale])
    trimmed = view.aged(10.0, now=T0)
    assert trimmed.labels() == ["fresh"]
    assert trimmed.stale_dropped == 1
    assert view.stale_dropped == 0  # original untouched


def test_descriptor_view_is_observation_only_and_json_safe() -> None:
    import json

    view = FleetTensionView.from_descriptors([make_descriptor()])
    summary = view.summary()
    assert summary["mode"] == "observation_only"
    assert summary["behaviour_changes"] is False
    assert summary["coupling_w"] == 0.0
    json.dumps(summary)


# ── from_agent ────────────────────────────────────────────────────


def test_from_agent_reads_tick_count_and_liveness() -> None:
    agent = make_agents(1)[0]
    descriptor = AgentDescriptor.from_agent(agent)
    assert descriptor.tick == agent.tick_count
    assert agent.tick_count == 2  # range(2 + 0) ticks in make_agents
    assert descriptor.anchor_age_s >= 0.0
    assert descriptor.agent_id == str(agent.identity.id)
    assert set(descriptor.pillars or {}) == set(descriptor.positions)


def test_from_agent_without_engine_raises() -> None:
    with pytest.raises(ValueError, match="no equilibrium engine"):
        AgentDescriptor.from_agent(object())


def test_tick_count_is_public_and_read_only() -> None:
    agent = make_agents(1)[0]
    before = agent.tick_count
    agent.tick()
    assert agent.tick_count == before + 1
    with pytest.raises(AttributeError):
        agent.tick_count = 0  # type: ignore[misc]


# ── Module surface ────────────────────────────────────────────────


def test_public_exports_are_the_same_objects() -> None:
    import isonome.equilibrium as equilibrium_package

    assert AgentDescriptor is descriptor_module.AgentDescriptor
    assert DescriptorSnapshot is descriptor_module.DescriptorSnapshot
    assert equilibrium_package.AgentDescriptor is descriptor_module.AgentDescriptor
    assert DESCRIPTOR_MAX_BYTES == descriptor_module.DESCRIPTOR_MAX_BYTES == 512
    assert descriptor_module.DESCRIPTOR_MAGIC == b"IDSC"
    assert descriptor_module.DESCRIPTOR_VERSION == 1
