"""Tests for the tool declaration (DEP-062, P0): ``isonome/praxis/tools.py``.

The declaration is the first of four MCP seams (topic 2.6, research doc
``content/multi-agent/mcp-integration.md`` §2.10): ``{name, description,
inputSchema, annotations}`` as a listable, cacheable object, with no dispatch
and no execution.  These tests pin that shape and its boundaries.
"""

from __future__ import annotations

import ast
import json
import pathlib
from dataclasses import FrozenInstanceError

import pytest
from pydantic import BaseModel, Field, ValidationError

from isonome.praxis.orchestrator import Action
from isonome.praxis.pillar import PraxisPillar
from isonome.praxis.tools import (
    DEFAULT_TOOL_NAMES,
    ToolAnnotations,
    ToolArgs,
    ToolCatalog,
    ToolSpec,
    default_tool_catalog,
    default_tool_specs,
    tools_list,
)

REPO = pathlib.Path(__file__).resolve().parents[1]
TOOLS_SRC = REPO / "isonome" / "praxis" / "tools.py"


class TestToolArgs:
    """The argument model: six typed properties, one required."""

    def test_six_properties_and_one_required(self):
        schema = ToolArgs.model_json_schema()
        assert sorted(schema["properties"]) == [
            "dry_run",
            "payload",
            "retries",
            "tags",
            "target",
            "timeout_s",
        ]
        assert schema["required"] == ["target"]

    def test_retries_is_bounded(self):
        schema = ToolArgs.model_json_schema()
        retries = schema["properties"]["retries"]
        assert retries["type"] == "integer"
        assert retries["minimum"] == 0
        assert retries["maximum"] == 5

    def test_extra_arguments_are_refused(self):
        with pytest.raises(ValidationError):
            ToolArgs(target="x", unknown=1)

    def test_defaults_fill_the_optional_properties(self):
        args = ToolArgs(target="db")
        assert args.timeout_s == 30.0
        assert args.dry_run is False
        assert args.retries == 1
        assert args.tags == []
        assert args.payload == {}


class TestAnnotations:
    """Three booleans, frozen, round-trippable."""

    def test_defaults_are_all_false(self):
        a = ToolAnnotations()
        assert a.to_dict() == {
            "read_only": False,
            "destructive": False,
            "idempotent": False,
        }

    def test_frozen(self):
        a = ToolAnnotations(read_only=True)
        with pytest.raises(FrozenInstanceError):
            a.read_only = False  # type: ignore[misc]

    def test_round_trip(self):
        a = ToolAnnotations(read_only=False, destructive=True, idempotent=False)
        assert ToolAnnotations.from_dict(a.to_dict()) == a

    def test_from_dict_tolerates_missing_keys(self):
        assert ToolAnnotations.from_dict({}) == ToolAnnotations()


class TestToolSpecShape:
    """A spec is {name, description, inputSchema, annotations} and a digest."""

    def test_spec_from_the_args_model(self):
        spec = ToolSpec.from_args_model("fetch", "Read a resource.")
        schema = spec.input_schema
        assert schema["type"] == "object"
        assert sorted(schema["properties"]) == [
            "dry_run",
            "payload",
            "retries",
            "tags",
            "target",
            "timeout_s",
        ]
        assert schema["required"] == ["target"]
        assert schema["additionalProperties"] is False

    def test_schema_has_no_pydantic_titles_or_docstring(self):
        spec = ToolSpec.from_args_model("fetch", "Read a resource.")
        text = json.dumps(spec.input_schema)
        assert '"title"' not in text
        assert "description" not in spec.input_schema  # top-level docstring
        assert "Six properties" not in text

    def test_custom_args_model_is_used(self):
        class DeleteArgs(BaseModel):
            collection: str = Field(description="Which collection")
            force: bool = False

        spec = ToolSpec.from_args_model("delete", "Delete.", DeleteArgs)
        assert sorted(spec.input_schema["properties"]) == ["collection", "force"]
        assert spec.input_schema["required"] == ["collection"]

    def test_frozen_spec(self):
        spec = ToolSpec.from_args_model("fetch", "Read.")
        with pytest.raises(FrozenInstanceError):
            spec.name = "other"  # type: ignore[misc]

    @pytest.mark.parametrize("bad", ["", "has space", "a/b", "x" * 129])
    def test_invalid_names_rejected(self, bad):
        with pytest.raises(ValueError):
            ToolSpec.from_args_model(bad, "Read.")

    @pytest.mark.parametrize("good", ["fetch", "Delete-Database", "a", "x" * 128])
    def test_valid_name_grammar(self, good):
        assert ToolSpec.from_args_model(good, "Read.").name == good

    def test_description_is_required(self):
        with pytest.raises(ValueError):
            ToolSpec(name="fetch", description="")

    def test_to_dict_is_the_wire_shape(self):
        spec = ToolSpec.from_args_model("fetch", "Read a resource.")
        row = spec.to_dict()
        assert sorted(row) == ["annotations", "description", "inputSchema", "name"]
        assert row["name"] == "fetch"
        assert row["description"] == "Read a resource."
        assert row["annotations"] == {
            "read_only": False,
            "destructive": False,
            "idempotent": False,
        }

    def test_to_dict_is_json_serializable(self):
        row = ToolSpec.from_args_model("fetch", "Read.").to_dict()
        assert json.loads(json.dumps(row)) == row

    def test_to_dict_copies_the_schema(self):
        spec = ToolSpec.from_args_model("fetch", "Read.")
        row = spec.to_dict()
        row["inputSchema"]["properties"]["injected"] = {"type": "string"}
        assert "injected" not in spec.input_schema["properties"]
        assert "injected" not in spec.to_dict()["inputSchema"]["properties"]

    def test_from_dict_round_trip(self):
        spec = ToolSpec.from_args_model(
            "write", "Create.", annotations=ToolAnnotations(idempotent=False)
        )
        assert ToolSpec.from_dict(spec.to_dict()) == spec

    def test_from_dict_accepts_snake_case_schema(self):
        spec = ToolSpec(
            name="fetch",
            description="Read.",
            input_schema={"type": "object"},
        )
        rebuilt = ToolSpec.from_dict(
            {
                "name": "fetch",
                "description": "Read.",
                "input_schema": {"type": "object"},
            }
        )
        assert rebuilt == spec


class TestDigest:
    """The digest is the anchor a definition can be pinned to."""

    def test_digest_is_sha256_hex(self):
        d = ToolSpec.from_args_model("fetch", "Read.").digest()
        assert len(d) == 64
        assert all(c in "0123456789abcdef" for c in d)

    def test_digest_is_stable_across_equal_specs(self):
        a = ToolSpec.from_args_model("fetch", "Read.")
        b = ToolSpec.from_args_model("fetch", "Read.")
        assert a.digest() == b.digest()

    def test_digest_changes_with_description(self):
        a = ToolSpec.from_args_model("fetch", "Read.")
        assert a.with_description("Read something else.").digest() != a.digest()

    def test_digest_changes_with_annotation(self):
        base = ToolSpec.from_args_model("fetch", "Read.")
        marked = ToolSpec.from_args_model(
            "fetch", "Read.", annotations=ToolAnnotations(destructive=True)
        )
        assert marked.digest() != base.digest()

    def test_digest_changes_with_schema(self):
        base = ToolSpec.from_args_model("fetch", "Read.")
        other = ToolSpec(
            name="fetch", description="Read.", input_schema={"type": "object"}
        )
        assert other.digest() != base.digest()

    def test_with_description_leaves_the_original_alone(self):
        a = ToolSpec.from_args_model("fetch", "Read.")
        b = a.with_description("Other.")
        assert a.description == "Read."
        assert b.description == "Other."
        assert b.name == a.name == "fetch"


class TestCatalog:
    """A catalog lists by name; an unknown name is absent, never a default."""

    def test_empty_catalog(self):
        c = ToolCatalog()
        assert len(c) == 0
        assert c.tools_list() == []
        assert c.get("fetch") is None

    def test_register_then_get(self):
        spec = ToolSpec.from_args_model("fetch", "Read.")
        c = ToolCatalog([spec])
        assert c.get("fetch") == spec
        assert "fetch" in c
        assert list(c) == [spec]

    def test_duplicate_name_raises(self):
        c = ToolCatalog([ToolSpec.from_args_model("fetch", "Read.")])
        with pytest.raises(ValueError, match="already registered"):
            c.register(ToolSpec.from_args_model("fetch", "Read again."))

    def test_tools_list_is_sorted_by_name(self):
        c = ToolCatalog(
            [
                ToolSpec.from_args_model("write", "Create."),
                ToolSpec.from_args_model("analyze", "Compute."),
                ToolSpec.from_args_model("fetch", "Read."),
            ]
        )
        assert [row["name"] for row in c.tools_list()] == ["analyze", "fetch", "write"]
        assert c.names() == ("analyze", "fetch", "write")
        assert [s.name for s in c.specs()] == ["analyze", "fetch", "write"]

    def test_digests_map(self):
        c = default_tool_catalog()
        d = c.digests()
        assert sorted(d) == list(DEFAULT_TOOL_NAMES)
        assert len(set(d.values())) == 7

    def test_unknown_name_is_none_not_a_fallback(self):
        c = default_tool_catalog()
        assert c.get("delete_database") is None
        assert "delete_database" not in c
        assert "delete_database" not in [row["name"] for row in c.tools_list()]

    def test_tools_list_does_not_expose_the_stored_dict(self):
        c = default_tool_catalog()
        first = c.tools_list()
        first[0]["inputSchema"]["properties"].clear()
        second = c.tools_list()
        assert len(second[0]["inputSchema"]["properties"]) == 6


class TestDefaults:
    """Seven declarations — the seven names _infer_tool can emit."""

    def test_seven_names(self):
        specs = default_tool_specs()
        assert len(specs) == 7
        assert [s.name for s in specs] == list(DEFAULT_TOOL_NAMES)
        assert DEFAULT_TOOL_NAMES == (
            "analyze",
            "execute",
            "fetch",
            "report",
            "search",
            "validate",
            "write",
        )

    def test_every_spec_has_a_description_and_a_schema(self):
        for spec in default_tool_specs():
            assert spec.description
            assert spec.input_schema["type"] == "object"
            assert spec.input_schema["required"] == ["target"]

    def test_read_only_and_destructive_are_exclusive(self):
        for spec in default_tool_specs():
            a = spec.annotations
            if a.read_only:
                assert a.destructive is False
            if a.destructive:
                assert a.read_only is False

    def test_execute_is_destructive_because_it_is_the_catch_all(self):
        by_name = {s.name: s for s in default_tool_specs()}
        assert by_name["execute"].annotations.destructive is True
        assert [n for n, s in by_name.items() if s.annotations.destructive] == [
            "execute"
        ]

    def test_read_only_names(self):
        by_name = {s.name: s for s in default_tool_specs()}
        read_only = sorted(n for n, s in by_name.items() if s.annotations.read_only)
        assert read_only == ["analyze", "fetch", "report", "search", "validate"]

    def test_write_mutates_and_is_not_idempotent(self):
        by_name = {s.name: s for s in default_tool_specs()}
        assert by_name["write"].annotations.to_dict() == {
            "read_only": False,
            "destructive": False,
            "idempotent": False,
        }

    def test_digests_are_stable_across_builds(self):
        assert {s.name: s.digest() for s in default_tool_specs()} == {
            s.name: s.digest() for s in default_tool_specs()
        }

    def test_default_tool_catalog_lists_the_same_seven(self):
        assert [row["name"] for row in default_tool_catalog().tools_list()] == list(
            DEFAULT_TOOL_NAMES
        )

    def test_tools_list_matches_the_catalog(self):
        assert tools_list() == default_tool_catalog().tools_list()

    def test_tools_list_accepts_extra_specs(self):
        extra = ToolSpec.from_args_model("delete_database", "Drop it.")
        rows = tools_list(default_tool_specs() + (extra,))
        assert len(rows) == 8
        assert next(r["name"] for r in rows) == "analyze"
        assert "delete_database" in [r["name"] for r in rows]

    def test_tools_list_rejects_duplicate_names(self):
        with pytest.raises(ValueError):
            tools_list(
                [
                    ToolSpec.from_args_model("fetch", "a"),
                    ToolSpec.from_args_model("fetch", "b"),
                ]
            )

    def test_tools_list_is_json_serializable(self):
        rows = tools_list()
        assert json.loads(json.dumps(rows)) == rows


class TestPillarExposure:
    """The pillar can list its declarations; the catalog is not serialized."""

    def test_default_pillar_lists_seven(self):
        pillar = PraxisPillar(name="probe")
        rows = pillar.tools_list()
        assert [r["name"] for r in rows] == list(DEFAULT_TOOL_NAMES)

    def test_tools_list_works_before_initialize(self):
        pillar = PraxisPillar(name="probe")
        assert pillar.orchestrator is None
        assert len(pillar.tools_list()) == 7

    def test_custom_catalog_is_honoured(self):
        c = ToolCatalog([ToolSpec.from_args_model("custom_tool", "Do a custom thing.")])
        pillar = PraxisPillar(name="probe", tool_catalog=c)
        assert [r["name"] for r in pillar.tools_list()] == ["custom_tool"]
        assert pillar.tool_catalog is c

    def test_catalog_is_built_once(self):
        pillar = PraxisPillar(name="probe")
        first = pillar.tool_catalog
        assert pillar.tool_catalog is first

    def test_catalogs_are_not_shared_between_pillars(self):
        a = PraxisPillar(name="a")
        b = PraxisPillar(name="b")
        assert a.tool_catalog is not b.tool_catalog

    def test_registering_on_one_pillar_does_not_reach_another(self):
        a = PraxisPillar(name="a")
        b = PraxisPillar(name="b")
        a.tool_catalog.register(ToolSpec.from_args_model("extra", "Extra."))
        assert "extra" in a.tool_catalog
        assert "extra" not in b.tool_catalog


class TestScopeBoundary:
    """P0 is a declaration — no dispatch, no validation, no risk wiring."""

    def test_the_module_does_not_import_the_orchestrator(self):
        tree = ast.parse(TOOLS_SRC.read_text(encoding="utf-8"))
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
            elif isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
        assert imported == [
            "__future__",
            "copy",
            "hashlib",
            "json",
            "re",
            "collections.abc",
            "dataclasses",
            "typing",
            "pydantic",
        ]

    def test_the_module_names_no_dispatch_symbol(self):
        tree = ast.parse(TOOLS_SRC.read_text(encoding="utf-8"))
        idents = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        idents |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        for word in (
            "execute_batch",
            "executor_fn",
            "ActionOrchestrator",
            "ActionRisk",
        ):
            assert word not in idents

    def test_action_is_unchanged(self):
        assert len(Action.__dataclass_fields__) == 12
        assert "input_schema" not in Action.__dataclass_fields__
        assert Action.__dataclass_fields__["tool_name"].type == "str"

    def test_the_pillar_does_not_serialize_the_catalog(self):
        pillar = PraxisPillar(name="probe")
        payload = pillar.serialize()
        text = json.dumps(payload)
        assert "tool_catalog" not in text
        assert "inputSchema" not in text

    def test_listing_changes_nothing_observable(self):
        pillar = PraxisPillar(name="probe")
        before = pillar.serialize()
        pillar.tools_list()
        assert pillar.serialize() == before
