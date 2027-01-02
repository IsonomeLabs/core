"""Tests pinning the measurements in ``examples/sdk_surface_probe.py``.

Topic 3.1 (open-source agentic SDK).  Each test pins one number the research
doc quotes about isonome's developer surface, so the gap it describes cannot
silently close (or widen) without this file failing.
"""

from __future__ import annotations

import pytest

from examples.sdk_surface_probe import (
    extension_cell,
    install_cell,
    interop_cell,
    namespace_cell,
    quickstart_cell,
    scaffold_cell,
    stability_cell,
    wheel_cell,
)


@pytest.fixture(scope="module")
def a() -> dict:
    return namespace_cell()


@pytest.fixture(scope="module")
def b() -> dict:
    return install_cell()


@pytest.fixture(scope="module")
def c() -> dict:
    return quickstart_cell()


@pytest.fixture(scope="module")
def d() -> dict:
    return scaffold_cell()


@pytest.fixture(scope="module")
def e() -> dict:
    return extension_cell()


@pytest.fixture(scope="module")
def f() -> dict:
    return interop_cell()


@pytest.fixture(scope="module")
def g() -> dict:
    return stability_cell()


class TestCellANamespace:
    """The top-level package exports one constant, not an SDK."""

    def test_top_level_exports_no_classes(self, a):
        assert a["top_level_declared_names"] == ["SERIALIZATION_SCHEMA_VERSION"]
        assert a["top_level_public_class_count"] == 0
        assert a["top_level_has_all"] is False

    def test_package_contains_far_more_than_it_exports(self, a):
        # 107 -> 108 with praxis/tools.py (DEP-062 P0): ToolSpec, ToolArgs,
        # ToolAnnotations, ToolCatalog are the 4 new classes and
        # default_tool_specs / default_tool_catalog / tools_list the 3 functions.
        # 108 -> 109 with praxis/dispatch.py (DEP-063 P1): ToolDispatcher and
        # UnknownToolError are the 2 new classes, no new functions.
        # DEP-068 P2, same module (python_files unchanged):
        # InvalidToolArgsError is the 1 new class, validate_tool_args the 1
        # public function (_err / _check_node are private).
        # DEP-064 (iteration-071), same modules: derive_action_risk is the 1
        # new public function in orchestrator.py (no new class or file;
        # DESTRUCTIVE_RISK_FLOOR / READ_ONLY_RISK_CEILING are constants).
        # DEP-070 (iteration-073): CacheEntryAge is the 1 new class in
        # praxis/calibration_cache.py (3 methods, no new public function, no
        # new file).
        # DEP-073 (iteration-075): core/chunk_cursor.py is the 1 new file and
        # ChunkCursor the 1 new class (no new public function).
        # DEP-076 (iteration-078): the duplicate EmergencyStop class in
        # core/layers/reflex.py is removed (reflex re-exports the one in
        # core/safety.py), so the package holds 1 fewer class: 247 → 246.
        # DEP-080 (iteration-079): DeliveryPolicy is the 1 new class in
        # core/safety.py (5 methods, one new public property group, no new
        # file, no new public function): 246 → 247.
        assert a["python_files"] == 111
        assert a["public_classes"] == 247
        assert a["public_functions"] == 34
        assert a["docstring_coverage"] == pytest.approx(0.879, abs=1e-4)

    def test_twelve_subpackages(self, a):
        assert a["subpackages"] == [
            "bridge", "cognition", "core", "equilibrium", "llm", "mneme",
            "praxis", "presets", "safety", "sim", "types", "utils",
        ]

    def test_two_agent_entry_points_neither_top_level(self, a):
        assert a["agent_entry_point_count"] == 2
        assert a["agent_entry_points_reachable_from_top_level"] == []

    def test_readme_documents_only_the_layered_agent(self, a):
        assert a["readme_mentions_isonome_agent"] is False
        assert a["readme_mentions_pillar"] is False


class TestCellBInstallClosure:
    """The declared dependency set cannot import the agent."""

    def test_declared_dependencies_are_four(self, b):
        assert b["declared_dependency_names"] == ["numpy", "pydantic", "rich", "typer"]
        assert list(b["extras"]) == ["pi0", "vla", "sim", "dev"]

    def test_all_thirteen_public_modules_import(self, b):
        assert len(b["public_modules"]) == 13
        assert b["importable_with_declared_deps_count"] == 13
        assert b["importable_with_declared_deps_only"] == b["public_modules"]
        assert b["failed_with_declared_deps_count"] == 0

    def test_numpy_is_the_first_wall(self, b):
        assert "isonome.types" in b["fails_when_only_numpy_blocked"]
        assert len(b["fails_when_only_numpy_blocked"]) == 6
        assert "isonome/types/__init__.py" in b["first_import_line_needing_numpy"]

    def test_torch_is_no_longer_required_at_import(self, b):
        # torch stays an optional (vla) extra; every public module imports
        # without it.  Construction-time failures name the extra (DEP-044).
        assert b["fails_when_only_torch_blocked"] == []

    def test_declaring_numpy_closes_the_import_closure(self, b):
        assert b["importable_if_numpy_declared_count"] == 13
        assert b["still_failing_after_numpy_declared"] == []

    def test_version_literals_agree_between_pyproject_and_package(self, b):
        # iteration-060 aligned isonome.__version__ with pyproject (DEP-047
        # half one).  The skew that remains is entirely the stale egg-info on
        # disk (DEP-055): pyproject == package == 0.2.0, metadata says 0.1.0.
        assert b["pyproject_version"] == "0.2.0"
        assert b["package_dunder_version"] == "0.2.0"
        assert b["in_tree_egg_info_version"] == "0.1.0"
        assert b["installed_metadata_version"] == "0.1.0"
        assert b["version_skew_detected"] is True  # shadow only
        assert b["distinct_version_literals"] == ["0.1.0", "0.2.0"]

    def test_console_script_is_declared(self, b):
        assert b["console_script_declared"] == ["isonome"]


class TestCellCQuickstart:
    """The README's snippets resolve, and then the Agent call fails."""

    def test_readme_imports_resolve(self, c):
        assert c["readme_import_edges"] == 2
        assert c["readme_all_imports_resolve"] is True
        assert c["readme_imports_unresolved"] == []

    def test_readme_examples_exist_in_the_checkout(self, c):
        assert c["readme_examples_present"] == len(c["readme_examples_referenced"])
        assert c["readme_examples_present"] == 2

    def test_documented_agent_call_fails_on_the_missing_urdf(self, c):
        assert c["appconfig_from_readme_constructs"] is True
        assert c["agent_from_readme_constructs"] is False
        # DEP-045: a named error whose message names soma.urdf_path
        assert c["agent_from_readme_error"] == "MissingURDFError"

    def test_pypi_does_not_serve_the_package_yet(self, c):
        if c["pypi_published"] is None:
            pytest.skip("no network")
        assert c["pypi_published"] is False
        assert c["pypi_http_status"] == "404"

    def test_readme_names_a_closed_calibration_pipeline(self, c):
        assert c["readme_quotes_a_calibration_pipeline"] is True
        assert "isonome" in c["readme_pip_install_commands"]


class TestCellDScaffold:
    """`isonome init` writes a project that resolves (DEP-045 fixed)."""

    def test_init_creates_twelve_files(self, d):
        assert d["init_exit_code"] == 0
        assert d["files_created"] == 12
        assert "urdf/robot.urdf" in d["file_list"]

    def test_config_references_a_urdf_the_scaffold_writes(self, d):
        assert d["config_urdf_path"] == "urdf/robot.urdf"
        assert d["config_urdf_target_exists"] is True
        assert "urdf" in d["directories_created"]

    def test_scaffold_test_passes_out_of_the_box(self, d):
        assert d["scaffold_test_uses_zero_config"] is True
        assert d["scaffold_test_exit_code"] == 0
        assert "passed" in d["scaffold_test_summary"]

    def test_zero_config_agent_constructs(self, d):
        assert d["zero_config_agent_constructs"] is True
        assert d["zero_config_agent_error"] is None
        assert d["default_config_urdf_path_repr"] == "None (SomaConfig.urdf_path default)"

    def test_four_layer_templates_are_scaffolded(self, d):
        assert len(d["scaffold_layer_templates"]) == 4


class TestCellEExtension:
    """No entry points, no discovery, and layers_dir is never read."""

    def test_no_entry_point_groups_declared(self, e):
        assert e["declared_entry_point_group_count"] == 0
        assert e["dynamic_discovery_calls_in_package"] == 0

    def test_layer_base_exports_are_thirteen(self, e):
        assert e["layer_base_export_count"] == 13

    def test_layers_dir_is_declared_but_not_read(self, e):
        assert e["files_referencing_layers_dir"] == ["isonome/core/config.py"]
        assert e["layers_dir_is_read_by_runtime"] is False


class TestCellFInterop:
    """The package speaks no wire protocol and publishes no agent card."""

    def test_no_protocol_tokens(self, f):
        assert f["protocol_token_hit_count"] == 0
        assert f["package_speaks_wire_protocol"] is False
        assert f["agent_card_published"] is False

    def test_deploy_manifest_has_six_fields(self, f):
        assert f["deployment_manifest_field_count"] == 6
        assert f["deployment_manifest_fields"] == [
            "source_package", "package_manifest", "robot_ip",
            "protocol", "copied_config", "deployed_at",
        ]

    def test_isonome_toml_manifest_is_one_key(self, f):
        assert f["scaffold_isonome_toml_lines"] == ["[tool.isonome]", "agent_name"]

    def test_dashboard_is_the_only_http_server(self, f):
        assert f["dashboard_http_server_exists"] is True


class TestCellGStability:
    """Pre-1.0, no change log, no stability document, no CI."""

    def test_version_is_pre_one(self, g):
        assert g["private_1_0"] is True
        assert g["version_skew"] is False
        assert g["package_version"] == g["pyproject_version"] == "0.2.0"

    def test_no_stability_documents(self, g):
        assert g["stability_doc_count"] == 0
        assert g["stability_docs_present"]["CHANGELOG.md"] is False
        assert g["stability_docs_present"]["VERSIONING.md"] is False

    def test_no_ci_workflows(self, g):
        assert g["ci_workflow_count"] == 0

    def test_no_typing_marker_or_type_checker_config(self, g):
        assert g["py_typed_marker"] is False
        assert g["mypy_config_in_pyproject"] is False

    def test_schema_version_is_one_and_wired(self, g):
        assert g["schema_version"] == 1
        assert g["schema_version_references_in_package"] == 21

    def test_no_public_api_snapshot_test(self, g):
        assert g["public_api_snapshot_tests"] == []


class TestCellHWheel:
    """What ships: the package only — no examples, no tests, no dashboard."""

    def test_wheel_contents(self):
        w = wheel_cell()
        if not w.get("available"):
            pytest.skip("hatchling not installed")
        assert w["built"] is True
        assert w["examples_shipped"] == 0
        assert w["tests_shipped"] == 0
        assert w["dashboard_shipped"] == 0
        # +1: isonome/praxis/tools.py (DEP-062 P0); +1: praxis/dispatch.py (DEP-063 P1)
        # +1: isonome/core/reflex_deadline.py (DEP-072 P0)
        assert w["file_count"] == 115
        assert any("isonome = isonome.cli:app" in ln for ln in w["entry_points"])
        assert w["has_py_typed"] is False
        joined = "\n".join(w["requires_dist"])
        assert "numpy>=1.24" in joined
        assert "torch; extra == 'vla'" in joined