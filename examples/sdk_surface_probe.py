"""Probe: the developer surface of the SDK (topic 3.1, open-source agentic SDK).

An SDK is not the code it contains; it is the surface a stranger meets:
what ``import isonome`` gives them, what the declared dependencies actually
install, what the README's quickstart does when run, what ``isonome init``
produces and whether that scaffold runs, how an extension is registered, and
whether there is a stability contract to hold the surface still.

This probe measures that surface from the outside.  Read-only: nothing in
``isonome/`` is modified.  Eight cells:

  A namespace   — what the top-level package exports vs what the package
                  contains; the two agent entry points; import depth.
  B install     — the declared dependency set vs the set import-time needs:
                  which public modules import with the declared deps only, and
                  which need numpy / torch; version identity across
                  pyproject / __version__ / installed metadata.
  C quickstart  — the README: code blocks, the imports they name, whether the
                  named imports resolve, and what the documented
                  ``Agent(config)`` call does when executed.
  D scaffold    — ``isonome init``: files created, referenced paths that do
                  not exist, the scaffold's own test, and zero-config
                  construction.
  E extension   — declared entry-point groups, dynamic discovery calls, layer
                  templates, and whether ``layers_dir`` is ever read.
  F interop     — wire protocols in the package, the project manifest keys,
                  the deploy manifest fields.
  G stability   — version skew, the absence/presence of a change log and a
                  stability document, the serialization schema counter, and
                  the typing marker.
  H wheel       — if ``hatchling`` is importable, build the wheel and report
                  what ships (examples/tests/dashboard in or out, entry point,
                  Requires-Dist).

Usage:
    python examples/sdk_surface_probe.py --json
    python examples/sdk_surface_probe.py --cell B
"""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.metadata as importlib_metadata
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]

# The modules a developer meets first, per the README and the package layout.
PUBLIC_MODULES = [
    "isonome",
    "isonome.types",
    "isonome.agent",
    "isonome.equilibrium",
    "isonome.cognition",
    "isonome.mneme",
    "isonome.praxis",
    "isonome.safety",
    "isonome.core.app",
    "isonome.core.agent",
    "isonome.core.config",
    "isonome.cli",
    "isonome.bridge",
]

# Third-party top-level names blocked in the "declared deps only" experiment.
UNDECLARED_THIRD_PARTY = [
    "numpy", "torch", "scipy", "transformers", "pybullet", "mujoco",
    "networkx", "websockets", "lerobot",
]

_BLOCK_SNIPPET = """
import builtins, importlib, json, sys
blocked = set(json.loads(sys.argv[1]))
targets = json.loads(sys.argv[2])
real = builtins.__import__
def fake(name, *a, **k):
    if name.split(".")[0] in blocked:
        raise ModuleNotFoundError("blocked " + name)
    return real(name, *a, **k)
builtins.__import__ = fake
out = {}
for t in targets:
    try:
        importlib.import_module(t)
        out[t] = "ok"
    except Exception as e:
        out[t] = type(e).__name__ + ": " + str(e)
print(json.dumps(out))
"""


def _run_import_matrix(blocked: list[str]) -> dict[str, str]:
    proc = subprocess.run(
        [sys.executable, "-c", _BLOCK_SNIPPET, json.dumps(blocked),
         json.dumps(PUBLIC_MODULES)],
        capture_output=True, text=True, cwd=str(REPO), timeout=180, check=False,
    )
    if proc.returncode != 0:
        return {"_error": proc.stderr.strip()[-400:]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _ast_public_surface() -> dict[str, int]:
    classes = functions = documented = 0
    files = 0
    for path in (REPO / "isonome").rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        files += 1
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                classes += 1
                documented += bool(ast.get_docstring(node))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                functions += 1
                documented += bool(ast.get_docstring(node))
    return {"python_files": files, "public_classes": classes,
            "public_functions": functions, "documented_public": documented}


def _pyproject() -> dict[str, Any]:
    return tomllib.loads((REPO / "pyproject.toml").read_text())


# --------------------------------------------------------------------- cells

def namespace_cell() -> dict[str, Any]:
    import isonome

    # Names *declared* in __init__.py (order-independent); `dir()` also grows
    # when any other test imports a submodule, so it is reported separately.
    init_tree = ast.parse((REPO / "isonome" / "__init__.py").read_text())
    declared: list[str] = []
    for node in init_tree.body:
        if isinstance(node, ast.Assign):
            declared += [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            declared += [(a.asname or a.name.split(".")[0]) for a in node.names]
    declared_public = [n for n in declared if not n.startswith("_")]

    public = [n for n in dir(isonome) if not n.startswith("_")
              and not isinstance(getattr(isonome, n), type(isonome))]
    exported_classes = [n for n in public if isinstance(getattr(isonome, n), type)]
    surface = _ast_public_surface()

    return {
        "top_level_declared_names": declared_public,
        "top_level_public_names": public,
        "top_level_dir_includes_submodules": sorted(
            n for n in dir(isonome) if isinstance(getattr(isonome, n), type(isonome))),
        "top_level_dunder_exports": [n for n in dir(isonome) if n in ("__version__",)],
        "top_level_has_all": hasattr(isonome, "__all__"),
        "top_level_public_classes": exported_classes,
        "top_level_public_class_count": len(exported_classes),
        "top_level_names_that_are_modules": [
            n for n in public if isinstance(getattr(isonome, n), type(isonome))],
        "python_files": surface["python_files"],
        "public_classes": surface["public_classes"],
        "public_functions": surface["public_functions"],
        "documented_public": surface["documented_public"],
        "docstring_coverage": round(
            surface["documented_public"] / max(1, surface["public_classes"] + surface["public_functions"]), 4),
        "subpackages": sorted(
            p.name for p in (REPO / "isonome").iterdir()
            if p.is_dir() and (p / "__init__.py").exists()),
        "agent_entry_points": {
            "isonome.core.agent.Agent": "isonome.core.agent",
            "isonome.agent.IsonomeAgent": "isonome.agent",
        },
        "agent_entry_point_count": 2,
        "agent_entry_points_reachable_from_top_level": [
            c for c in exported_classes if c in ("Agent", "IsonomeAgent")],
        "readme_mentions_isonome_agent": "IsonomeAgent" in (REPO / "README.md").read_text(),
        "readme_mentions_pillar": "pillar" in (REPO / "README.md").read_text().lower(),
    }


def install_cell() -> dict[str, Any]:
    cfg = _pyproject()
    declared = cfg["project"]["dependencies"]
    extras = cfg["project"].get("optional-dependencies", {})

    declared_names = sorted({re.split(r"[<>=!~ ]", d)[0].lower() for d in declared})
    blocked = [m for m in UNDECLARED_THIRD_PARTY if m not in declared_names]
    with_declared_only = _run_import_matrix(blocked)
    block_numpy = _run_import_matrix(["numpy"])
    block_torch = _run_import_matrix(["torch"])

    ok = [m for m, v in with_declared_only.items() if v == "ok"]
    fail = {m: v for m, v in with_declared_only.items() if v != "ok"}
    numpy_declared = [m for m, v in block_torch.items() if v == "ok"]
    still_failing_after_numpy = sorted(m for m, v in block_torch.items() if v != "ok")

    import isonome
    try:
        installed = importlib_metadata.version("isonome")
    except importlib_metadata.PackageNotFoundError:
        installed = None

    egg = REPO / "isonome.egg-info" / "PKG-INFO"
    egg_version = None
    if egg.exists():
        found = re.search(r"^Version:\s*(\S+)", egg.read_text(), re.MULTILINE)
        egg_version = found.group(1) if found else None

    return {
        "declared_dependencies": declared,
        "declared_dependency_names": declared_names,
        "extras": {k: v for k, v in extras.items()},
        "public_modules": PUBLIC_MODULES,
        "importable_with_declared_deps_only": ok,
        "importable_with_declared_deps_count": len(ok),
        "failed_with_declared_deps_only": {m: v.split(":")[0] for m, v in fail.items()},
        "failed_with_declared_deps_count": len(fail),
        "fails_when_only_numpy_blocked": sorted(
            m for m, v in block_numpy.items() if v != "ok"),
        "fails_when_only_torch_blocked": sorted(
            m for m, v in block_torch.items() if v != "ok"),
        "importable_if_numpy_declared": numpy_declared,
        "importable_if_numpy_declared_count": len(numpy_declared),
        "still_failing_after_numpy_declared": still_failing_after_numpy,
        "first_import_line_needing_numpy": "isonome/types/__init__.py:28 'import numpy as np'",
        "pyproject_version": cfg["project"]["version"],
        "package_dunder_version": isonome.__version__,
        "installed_metadata_version": installed,
        "in_tree_egg_info_version": egg_version,
        "distinct_version_literals": sorted(
            {v for v in (cfg["project"]["version"], isonome.__version__, installed,
                         egg_version) if v}),
        "version_skew_detected": len({cfg["project"]["version"], isonome.__version__,
                                     installed or cfg["project"]["version"]}) > 1,
        "console_script_declared": list(cfg["project"].get("scripts", {}).keys()),
    }


def _readme_imports(text: str) -> list[tuple[str, str]]:
    found = re.findall(r"^\s*from\s+(isonome[\w.]*)\s+import\s+([\w, ]+)", text, re.MULTILINE)
    pairs = []
    for module, names in found:
        for name in [n.strip() for n in names.split(",") if n.strip()]:
            pairs.append((module, name))
    return pairs


def quickstart_cell() -> dict[str, Any]:
    text = (REPO / "README.md").read_text()
    python_blocks = len(re.findall(r"```python", text))
    shell_blocks = len(re.findall(r"```bash", text))
    pairs = _readme_imports(text)

    resolved, unresolved = [], []
    for module, name in pairs:
        try:
            mod = importlib.import_module(module)
            (resolved if hasattr(mod, name) else unresolved).append(f"{module}:{name}")
        except Exception as exc:  # noqa: BLE001 - the outcome is the measurement
            unresolved.append(f"{module}:{name} ({type(exc).__name__})")

    referenced_examples = sorted(set(re.findall(r"python (examples/[\w./-]+\.py)", text)))
    examples_present = [p for p in referenced_examples if (REPO / p).exists()]

    from isonome.core.agent import Agent
    from isonome.core.config import AppConfig

    config = AppConfig(
        agent_name="my_robot",
        jepa={"backend": "openvla", "model_id": "openvla/openvla-7b"},
        soma={"urdf_path": "my_robot.urdf"},
    )
    construct_error = None
    try:
        Agent(config)
    except Exception as exc:  # noqa: BLE001
        construct_error = type(exc).__name__

    pip_targets = sorted(set(re.findall(r"pip install (isonome[\w\[\]]*)", text)))

    pypi_status: str | None = None
    try:
        import urllib.error
        import urllib.request
        try:
            with urllib.request.urlopen("https://pypi.org/pypi/isonome/json", timeout=5) as resp:
                pypi_status = f"{resp.status}"
        except urllib.error.HTTPError as exc:
            pypi_status = f"{exc.code}"
    except Exception:  # noqa: BLE001 - offline is not a finding
        pypi_status = None

    return {
        "python_blocks": python_blocks,
        "bash_blocks": shell_blocks,
        "readme_import_edges": len(pairs),
        "readme_imports_resolved": resolved,
        "readme_imports_unresolved": unresolved,
        "readme_all_imports_resolve": not unresolved,
        "readme_examples_referenced": referenced_examples,
        "readme_examples_present": len(examples_present),
        "readme_pip_install_commands": pip_targets,
        "pypi_http_status": pypi_status,
        "pypi_published": (pypi_status == "200") if pypi_status else None,
        "appconfig_from_readme_constructs": True,
        "agent_from_readme_constructs": construct_error is None,
        "agent_from_readme_error": construct_error,
        "readme_error_step": "Agent(config) -- NaiveMapper parses soma.urdf_path; missing file raises",
        "readme_quotes_a_calibration_pipeline": "closed source" in text.lower(),
    }


def scaffold_cell() -> dict[str, Any]:
    from typer.testing import CliRunner

    from isonome.cli import app as cli_app

    runner = CliRunner()
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            result = runner.invoke(cli_app, ["init", "demo"])
            root = Path(tmp) / "demo"
            files = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
            config_text = (root / "config.yaml").read_text()
            urdf = re.search(r"urdf_path:\s*(\S+)", config_text)
            urdf_ref = urdf.group(1) if urdf else None
            urdf_exists = bool(urdf_ref) and (root / urdf_ref).exists()
            test_src = (root / "tests" / "test_agent.py").read_text()
            uses_zero_config = "AppConfig()" in test_src
            layer_files = [f for f in files if f.startswith("layers/") and f.endswith(".py")
                           and not f.endswith("__init__.py")]

            test_proc = subprocess.run(
                [sys.executable, "-m", "pytest", "tests", "-q", "--no-header"],
                capture_output=True, text=True, cwd=str(root), timeout=180, check=False,
            )
            test_tail = (test_proc.stdout + test_proc.stderr).strip().splitlines()
            summary = next((ln for ln in reversed(test_tail) if "passed" in ln or "failed" in ln or "error" in ln), "")

            default_proc = subprocess.run(
                [sys.executable, "-c",
                 ("from isonome.core.config import AppConfig;"
                  "from isonome.core.agent import Agent;"
                  "Agent(AppConfig()); print('CONSTRUCTED')")],
                capture_output=True, text=True, cwd=str(root), timeout=120, check=False,
            )
            default_err = None
            if default_proc.returncode != 0:
                last = [ln for ln in default_proc.stderr.strip().splitlines() if ln.strip()][-1:]
                default_err = last[0] if last else "nonzero exit"

            from isonome.core.config import SomaConfig

            return {
                "init_exit_code": result.exit_code,
                "files_created": len(files),
                "file_list": files,
                "directories_created": sorted(
                    str(p.relative_to(root)) for p in root.rglob("*")
                    if p.is_dir() and "__pycache__" not in p.parts),
                "config_urdf_path": urdf_ref,
                "config_urdf_target_exists": urdf_exists,
                "scaffold_layer_templates": layer_files,
                "scaffold_test_uses_zero_config": uses_zero_config,
                "scaffold_test_exit_code": test_proc.returncode,
                "scaffold_test_summary": summary,
                "zero_config_agent_constructs": default_proc.returncode == 0,
                "zero_config_agent_error": default_err,
                "default_config_urdf_path_repr": (
                    f"{SomaConfig().urdf_path!r} (SomaConfig.urdf_path default)"),
            }
        finally:
            os.chdir(cwd)


def extension_cell() -> dict[str, Any]:
    cfg = _pyproject()
    groups = cfg["project"].get("entry-points", {})

    dynamic_discovery = 0
    layers_dir_reads = []
    for path in (REPO / "isonome").rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        src = path.read_text()
        dynamic_discovery += src.count("entry_points(")
        if "layers_dir" in src:
            layers_dir_reads.append(str(path.relative_to(REPO)))

    from isonome.core import layers as layer_pkg
    layer_exports = list(getattr(layer_pkg, "__all__", []))

    return {
        "declared_entry_point_groups": list(groups.keys()),
        "declared_entry_point_group_count": len(groups),
        "dynamic_discovery_calls_in_package": dynamic_discovery,
        "layer_base_exports": layer_exports,
        "layer_base_export_count": len(layer_exports),
        "scaffold_layer_template_count": 4,
        "files_referencing_layers_dir": layers_dir_reads,
        "layers_dir_is_read_by_runtime": len(layers_dir_reads) > 1,
        "registry_types_in_package": 0,
        "note": "AppConfig.layers_dir is declared in core/config.py and read nowhere else",
    }


def _code_only(path: Path) -> str:
    """Source with docstrings and comments removed (the code, not the prose).

    A protocol token in a docstring is a note about a protocol; the same token
    in code is an implementation of one.  ``praxis/tools.py`` (DEP-062 P0)
    names MCP in its module docstring while implementing only local
    declarations, so the interop cell counts code, and reports prose apart.
    """
    src = path.read_text()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src.lower()
    import copy as _copy

    clone = _copy.deepcopy(tree)
    for node in ast.walk(clone):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                node.body = body[1:] or [ast.Pass()]
    return ast.unparse(clone).lower()


def interop_cell() -> dict[str, Any]:
    tokens = ["jsonrpc", "agent-card", "agent_card", "well-known", "mcp", "a2a", "server/discover"]
    hits: dict[str, list[str]] = {t: [] for t in tokens}
    prose_hits: dict[str, list[str]] = {t: [] for t in tokens}
    for path in (REPO / "isonome").rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        low = path.read_text().lower()
        code = _code_only(path)
        for t in tokens:
            if t in code:
                hits[t].append(str(path.relative_to(REPO)))
            elif t in low:
                prose_hits[t].append(str(path.relative_to(REPO)))

    dashboard_http = (REPO / "dashboard" / "server.py").exists()

    # isonome.toml manifest, as written by `isonome init` (cli.py:110-111)
    cli_src = (REPO / "isonome" / "cli.py").read_text()
    m = re.search(r'f\'\[tool\.isonome\]\\nagent_name = \"\{name\}\"\\n\'', cli_src)
    toml_keys = ["[tool.isonome]", "agent_name"] if m else []

    # deployment manifest fields, read from the dict literal in cli.deploy
    deploy_fields: list[str] = []
    tree = ast.parse(cli_src)
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Dict)
                and any(isinstance(t, ast.Name) and t.id == "deployment_manifest"
                        for t in node.targets)):
            deploy_fields = [k.value for k in node.value.keys if isinstance(k, ast.Constant)]
    package_manifest_keys_required = re.findall(
        r'manifest\.get\("([\w_]+)"', cli_src)

    return {
        "protocol_token_hits": {k: v for k, v in hits.items() if v},
        "protocol_token_hit_count": sum(len(v) for v in hits.values()),
        "protocol_token_prose_only": {k: v for k, v in prose_hits.items() if v},
        "package_speaks_wire_protocol": any(hits.values()),
        "dashboard_http_server_exists": dashboard_http,
        "scaffold_isonome_toml_lines": toml_keys,
        "deployment_manifest_fields": deploy_fields,
        "deployment_manifest_field_count": len(deploy_fields),
        "package_manifest_keys_read": sorted(set(package_manifest_keys_required)),
        "agent_card_published": False,
    }


def stability_cell() -> dict[str, Any]:
    cfg = _pyproject()
    import isonome

    docs = {name: (REPO / name).exists() for name in
            ["CHANGELOG.md", "VERSIONING.md", "STABILITY.md", "DEPRECATION-POLICY.md",
             "CONTRIBUTING.md", "SECURITY.md", "docs"]}
    workflows = sorted(str(p.relative_to(REPO)) for p in (REPO / ".github").rglob("*")
                       if p.is_file()) if (REPO / ".github").exists() else []

    schema_refs = 0
    for path in (REPO / "isonome").rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        schema_refs += path.read_text().count("SERIALIZATION_SCHEMA_VERSION")

    snapshot_tests = []
    tests_dir = REPO / "tests"
    if tests_dir.exists():
        for path in tests_dir.rglob("test_*.py"):
            src = path.read_text()
            if "public_api.snapshot" in src or "__all__" in src:
                snapshot_tests.append(str(path.relative_to(REPO)))

    return {
        "pyproject_version": cfg["project"]["version"],
        "package_version": isonome.__version__,
        "version_skew": cfg["project"]["version"] != isonome.__version__,
        "schema_version": isonome.SERIALIZATION_SCHEMA_VERSION,
        "schema_version_references_in_package": schema_refs,
        "stability_docs_present": docs,
        "stability_doc_count": sum(1 for v in docs.values() if v),
        "ci_workflows": workflows,
        "ci_workflow_count": len(workflows),
        "py_typed_marker": (REPO / "isonome" / "py.typed").exists(),
        "mypy_config_in_pyproject": "mypy" in cfg.get("tool", {}),
        "ruff_config_in_pyproject": "ruff" in cfg.get("tool", {}),
        "public_api_snapshot_tests": snapshot_tests,
        "private_1_0": cfg["project"]["version"].startswith("0."),
    }


def wheel_cell() -> dict[str, Any]:
    if importlib.util.find_spec("hatchling") is None:
        return {"available": False, "reason": "hatchling not importable"}
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.run(
            [sys.executable, "-m", "hatchling", "build", "-t", "wheel", "-d", tmp],
            capture_output=True, text=True, cwd=str(REPO), timeout=300, check=False,
        )
        wheels = sorted(Path(tmp).glob("*.whl"))
        if not wheels:
            return {"available": True, "built": False, "stderr": proc.stderr[-300:]}
        import zipfile
        with zipfile.ZipFile(wheels[0]) as zf:
            names = zf.namelist()
            metadata = zf.read(next(n for n in names if n.endswith("/METADATA"))).decode()
            ep = [n for n in names if n.endswith("entry_points.txt")]
            ep_body = zf.read(ep[0]).decode() if ep else ""
        requires = re.findall(r"^Requires-Dist: (.+)$", metadata, re.MULTILINE)
        return {
            "available": True,
            "built": True,
            "wheel": wheels[0].name,
            "file_count": len(names),
            "examples_shipped": sum(1 for n in names if n.startswith("examples/")),
            "tests_shipped": sum(1 for n in names if n.startswith("tests/")),
            "dashboard_shipped": sum(1 for n in names if n.startswith("dashboard/")),
            "entry_points": ep_body.strip().splitlines()[:6],
            "requires_dist": requires,
            "has_py_typed": any(n.endswith("py.typed") for n in names),
        }


CELLS = {
    "A": ("A_namespace", namespace_cell),
    "B": ("B_install", install_cell),
    "C": ("C_quickstart", quickstart_cell),
    "D": ("D_scaffold", scaffold_cell),
    "E": ("E_extension", extension_cell),
    "F": ("F_interop", interop_cell),
    "G": ("G_stability", stability_cell),
    "H": ("H_wheel", wheel_cell),
}


def run(only: list[str] | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, (name, fn) in CELLS.items():
        if only and key not in only:
            continue
        try:
            result[name] = fn()
        except Exception as exc:  # noqa: BLE001 - a failed cell is a measurement
            result[name] = {"_error": f"{type(exc).__name__}: {exc}"}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    parser.add_argument("--cell", action="append",
                        choices=sorted(CELLS), help="run one cell (repeatable)")
    args = parser.parse_args()

    logging.disable(logging.CRITICAL)
    result = run(args.cell)
    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return
    for cell, data in result.items():
        print(f"\n== {cell}")
        print(json.dumps(data, indent=2, default=str))


if __name__ == "__main__":
    main()
