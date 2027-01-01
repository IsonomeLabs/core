"""Tests for TensionSnapshot serialization — DEP-028.

``TensionSnapshot.axes`` is a ``frozenset[TensionAxis]``. Python-mode
``model_dump()`` on a non-empty frozenset of models raises
``TypeError: unhashable type: 'dict'`` because pydantic hashes each element
dict when building the python-mode value. A ``field_serializer`` now dumps a
deterministic, id-sorted list of element dicts instead.

Pins:
- python mode and JSON mode agree on the five keys and on every axis element
- order is sorted by axis id and independent of insertion order
- empty-axes snapshot dumps cleanly
- ``model_dump()`` output is plain dicts/lists (no models, no frozensets)
- frozen / hash semantics unchanged; ``model_copy(update=...)`` still works
- JSON round-trip reconstructs an equal snapshot
"""
from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from isonome.agent import IsonomeAgent
from isonome.types import Pillar, TensionAxis, TensionSnapshot

SNAPSHOT_KEYS = {"timestamp", "axes", "agent_id", "trigger", "tick"}
AXIS_KEYS = {
    "id",
    "pillar",
    "pole_left",
    "pole_right",
    "position",
    "default_position",
    "damping",
    "configured_damping",
    "learning_rate",
    "clip",
}


def _axis(axis_id: str, pillar: Pillar = Pillar.COGNITION, position: float = 0.0) -> TensionAxis:
    return TensionAxis(
        id=axis_id,
        pillar=pillar,
        pole_left="left",
        pole_right="right",
        position=position,
        default_position=position,
    )


def _snap(ids: list[str]) -> TensionSnapshot:
    return TensionSnapshot(
        axes=frozenset(_axis(i, position=0.1 * n) for n, i in enumerate(ids)),
        trigger="manual",
        tick=7,
    )


class TestDumpDoesNotRaise:
    def test_fresh_agent_snapshot_model_dump(self):
        """The live case from the tracker: an 8-axis engine snapshot."""
        snap = IsonomeAgent(name="x").engine.snapshot()
        assert len(snap.axes) == 8
        dumped = snap.model_dump()  # was: TypeError: unhashable type: 'dict'
        assert set(dumped) == SNAPSHOT_KEYS
        assert isinstance(dumped["axes"], list)
        assert len(dumped["axes"]) == 8

    def test_empty_axes_dumps(self):
        dumped = TensionSnapshot(axes=frozenset()).model_dump()
        assert dumped["axes"] == []
        assert set(dumped) == SNAPSHOT_KEYS

    def test_single_axis_dumps(self):
        dumped = TensionSnapshot(axes=frozenset({_axis("solo")})).model_dump()
        assert [a["id"] for a in dumped["axes"]] == ["solo"]

    def test_two_axes_dumps(self):
        dumped = _snap(["a", "b"]).model_dump()
        assert [a["id"] for a in dumped["axes"]] == ["a", "b"]


class TestPythonAndJsonModesAgree:
    def test_same_keys_fresh_agent(self):
        snap = IsonomeAgent(name="x").engine.snapshot()
        py = snap.model_dump()
        js = snap.model_dump(mode="json")
        assert set(py) == set(js) == SNAPSHOT_KEYS

    def test_axis_elements_agree_up_to_clip_container(self):
        snap = _snap(["explore_exploit", "fast_thorough", "safe_autonomous"])
        py = snap.model_dump()["axes"]
        js = snap.model_dump(mode="json")["axes"]
        assert [a["id"] for a in py] == [a["id"] for a in js]
        for p, j in zip(py, js):
            assert set(p) == set(j) == AXIS_KEYS
            for key in AXIS_KEYS - {"clip"}:
                assert p[key] == j[key], key
            # python mode keeps the declared tuple, json mode emits a list
            assert isinstance(p["clip"], tuple)
            assert isinstance(j["clip"], list)
            assert tuple(j["clip"]) == p["clip"]

    def test_pillar_enum_in_python_mode(self):
        dumped = _snap(["a"]).model_dump()
        assert dumped["axes"][0]["pillar"] is Pillar.COGNITION

    def test_pillar_string_in_json_mode(self):
        dumped = _snap(["a"]).model_dump(mode="json")
        assert dumped["axes"][0]["pillar"] == "cognition"

    def test_model_dump_json_parses_to_json_mode_dump(self):
        snap = _snap(["a", "b"])
        assert json.loads(snap.model_dump_json())["axes"] == snap.model_dump(mode="json")["axes"]


class TestDeterministicOrder:
    def test_sorted_by_axis_id(self):
        ids = ["zeta", "alpha", "mu", "beta", "omega"]
        dumped = _snap(ids).model_dump()
        got = [a["id"] for a in dumped["axes"]]
        assert got == sorted(ids)

    def test_order_independent_of_insertion_order(self):
        ids = ["c", "a", "b", "d"]
        first = _snap(ids).model_dump()["axes"]
        second = _snap(list(reversed(ids))).model_dump()["axes"]
        assert [a["id"] for a in first] == [a["id"] for a in second]

    def test_fresh_agent_axis_order_sorted(self):
        snap = IsonomeAgent(name="x").engine.snapshot()
        got = [a["id"] for a in snap.model_dump()["axes"]]
        assert got == sorted(a.id for a in snap.axes)

    def test_json_dump_is_stable_across_calls(self):
        snap = _snap(["b", "a", "c"])
        assert snap.model_dump_json() == snap.model_dump_json()


class TestPlainOutput:
    def test_no_model_or_frozenset_in_python_dump(self):
        snap = _snap(["a", "b"])
        dumped = snap.model_dump()
        assert isinstance(dumped["axes"], list)
        for element in dumped["axes"]:
            assert type(element) is dict
            assert type(element["id"]) is str

    def test_dump_is_json_dumps_able(self):
        snap = _snap(["a", "b"])
        # python mode: datetime + tuple need str; nothing else may be exotic
        text = json.dumps(snap.model_dump(), default=str)
        assert json.loads(text)["tick"] == 7

    def test_json_dump_is_strict_json(self):
        snap = _snap(["a", "b"])
        json.dumps(snap.model_dump(mode="json"), allow_nan=False)


class TestContractsUnchanged:
    def test_fields_still_five(self):
        assert set(TensionSnapshot.model_fields) == SNAPSHOT_KEYS

    def test_axes_annotation_is_frozenset(self):
        annotation = TensionSnapshot.model_fields["axes"].annotation
        assert "frozenset" in str(annotation)

    def test_axes_still_frozen_and_hashable(self):
        snap = _snap(["a", "b"])
        assert isinstance(snap.axes, frozenset)
        assert hash(snap) == hash(snap)
        assert snap in {snap}

    def test_axes_cannot_be_reassigned(self):
        snap = _snap(["a"])
        with pytest.raises(ValidationError):
            snap.axes = frozenset()  # type: ignore[misc]

    def test_model_copy_update_still_works(self):
        snap = _snap(["a", "b"])
        copy = snap.model_copy(update={"tick": 99})
        assert copy.tick == 99
        assert len(copy.axes) == 2
        assert [a["id"] for a in copy.model_dump()["axes"]] == ["a", "b"]

    def test_get_still_reads_the_frozenset(self):
        snap = _snap(["a", "b"])
        assert snap.get("a") is not None
        assert snap.get("nope") is None

    def test_to_vector_unchanged(self):
        snap = _snap(["a", "b"])
        assert snap.to_vector(["a", "b"]).shape == (2,)


class TestRoundTrip:
    def test_json_dump_round_trip(self):
        snap = _snap(["a", "b", "c"])
        rebuilt = TensionSnapshot(**snap.model_dump(mode="json"))
        assert rebuilt == snap

    def test_python_dump_round_trip(self):
        snap = _snap(["a", "b"])
        rebuilt = TensionSnapshot(**snap.model_dump())
        assert rebuilt == snap
        assert rebuilt.get("a") is not None

    def test_fresh_agent_round_trip_json(self):
        snap = IsonomeAgent(name="x").engine.snapshot()
        rebuilt = TensionSnapshot(**snap.model_dump(mode="json"))
        assert rebuilt == snap

    def test_round_trip_of_constructed_empty(self):
        snap = TensionSnapshot(axes=frozenset())
        assert TensionSnapshot(**snap.model_dump()) == snap


class TestExitQuestion:
    """Exit question: does model_dump() return the same 5 keys as json mode on
    an 8-axis agent, as a plain dict of plain values?"""

    def test_exit_question(self):
        snap = IsonomeAgent(name="x").engine.snapshot()
        py = snap.model_dump()
        js = snap.model_dump(mode="json")
        assert set(py) == set(js) == SNAPSHOT_KEYS
        assert len(py["axes"]) == len(js["axes"]) == 8
        assert [a["id"] for a in py["axes"]] == [a["id"] for a in js["axes"]]
        # plain values: nothing in the axes list is a pydantic model
        assert all(type(a) is dict for a in py["axes"])

    def test_exit_question_matches_json_payload(self):
        snap = IsonomeAgent(name="x").engine.snapshot()
        py = snap.model_dump()
        js = json.loads(snap.model_dump_json())
        assert py["axes"][0]["id"] == js["axes"][0]["id"]
        assert py["timestamp"].isoformat().replace("+00:00", "Z") == js["timestamp"]
