"""Static SDK-surface analysis for the dashboard's SDK SURFACE panel.

Reads the source tree only — no subprocess, no import of ``isonome`` — and
measures the six developer surfaces topic 3.1 named (namespace, install
closure, quickstart, scaffold, extension, stability).

The head line is the **install closure**.  Iteration-056 (DEP-044) declared
``numpy`` and moved every ``torch`` import off module scope; the subprocess
probe ``examples/sdk_surface_probe.py`` cell B measures that by blocking
undeclared names and counting the modules that still import (13/13).  This
module measures the same claim from the AST: the *module-scope* third-party
imports of every public module and everything it transitively reaches inside
``isonome``.  It costs milliseconds, so the dashboard can show it on every
request — and it can falsify itself: put ``import torch`` back at module scope
and the closure drops.

Guarded imports are counted separately and never block: a name imported inside
``try:`` is soft, inside ``if TYPE_CHECKING:`` is type-only (it never executes),
and inside a function body is deferred (the lazy-import shape DEP-044 used).

Defect flags (True = defect present, matching the dashboard's other panels):

  DEP-044  an undeclared name at module scope, or a public module whose
           closure needs one.
  DEP-045  RESOLVED (iteration-057): ``SomaConfig.urdf_path`` defaults to
           ``None`` (no body declared) and the ``init`` scaffold writes
           ``urdf/robot.urdf``; the flag fires again if the default reverts to
           a string that is not a file or the scaffold stops writing the URDF.
  DEP-046  no entry-point group declared, ``layers_dir`` read by nothing but
           the config file that defines it.
  DEP-047  more than one version literal, no stability doc, no CI workflow.
"""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

#: Mirrors ``examples/sdk_surface_probe.py::PUBLIC_MODULES``; a test pins the
#: two lists together so the panel and the probe cannot drift apart.
PUBLIC_MODULES: tuple[str, ...] = (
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
)

_STDLIB = set(getattr(sys, "stdlib_module_names", ())) | {"__future__", "isonome"}

_STABILITY_DOCS = (
    "CHANGELOG.md",
    "VERSIONING.md",
    "STABILITY.md",
    "DEPRECATION-POLICY.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
)

_DEP_RE = re.compile(r"[<>=!~;\[\s]")


def _dep_name(spec: str) -> str:
    return _DEP_RE.split(spec.strip())[0].lower()


def _module_name(rel: Path) -> tuple[str, bool]:
    """(module dotted name, is_package) for a path relative to ``isonome/``."""
    parts = list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
        return ".".join(parts), True
    return ".".join(parts), False


class _Scan:
    """Module-scope import record of one ``isonome`` module."""

    def __init__(self, module: str, is_package: bool) -> None:
        self.module = module
        self.package = module if is_package else module.rpartition(".")[0]
        self.hard: dict[str, set[int]] = {}
        self.guarded: dict[str, set[int]] = {}
        self.type_only: dict[str, set[int]] = {}
        self.deferred: dict[str, set[tuple[str, int]]] = {}
        self.internal: set[str] = set()

    # -- import resolution ------------------------------------------------
    def _targets(self, node: ast.AST) -> list[tuple[str, list[str], int]]:
        if isinstance(node, ast.Import):
            return [(a.name, [], node.lineno) for a in node.names]
        if isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = self.package.split(".") if self.package else []
                if node.level > 1:
                    parts = parts[: max(0, len(parts) - (node.level - 1))]
                base = ".".join([*parts, base] if base else parts)
            return [(base, [a.name for a in node.names], node.lineno)]
        return []

    def _put(self, bucket: dict[str, set[int]], name: str, lineno: int) -> None:
        bucket.setdefault(name, set()).add(lineno)

    def _record(self, node: ast.AST, bucket: str, func: str | None = None) -> None:
        for base, names, lineno in self._targets(node):
            if not base:
                continue
            top = base.split(".")[0]
            if top == "isonome":
                # Internal edges count only when the import actually runs at
                # import time; a TYPE_CHECKING or try-guarded edge does not.
                if bucket == "hard":
                    self.internal.add(base)
                    for n in names:
                        self.internal.add(f"{base}.{n}" if base else n)
                continue
            if top in _STDLIB:
                continue
            if bucket == "hard":
                self._put(self.hard, top, lineno)
            elif bucket == "guarded":
                self._put(self.guarded, top, lineno)
            elif bucket == "type_only":
                self._put(self.type_only, top, lineno)
            else:
                self.deferred.setdefault(top, set()).add((func or "<module>", lineno))
            # a local submodule can hide behind a third-party name only if the
            # package is vendored; nothing here is, so stop at the top name.

    # -- walk -------------------------------------------------------------
    def visit(self, tree: ast.Module) -> None:
        self._block(tree.body, bucket="hard", in_function=None)

    def _block(self, stmts: list[ast.stmt], *, bucket: str, in_function: str | None) -> None:
        for node in stmts:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self._record(node, bucket, func=in_function)
            elif isinstance(node, ast.If):
                test = node.test
                is_tc = (
                    (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING")
                    or (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")
                )
                if is_tc:
                    # TYPE_CHECKING is False at runtime: these never execute.
                    self._block(node.body, bucket="type_only", in_function=None)
                    continue
                # A module-scope ``if`` other than TYPE_CHECKING runs at import
                # time: keep it hard (pessimistic) so the closure cannot lie.
                self._block(node.body, bucket=bucket, in_function=in_function)
                self._block(node.orelse, bucket=bucket, in_function=in_function)
            elif isinstance(node, ast.Try):
                inner = "guarded" if in_function is None and bucket == "hard" else bucket
                self._block(node.body, bucket=inner, in_function=in_function)
                for h in node.handlers:
                    self._block(h.body, bucket=bucket, in_function=in_function)
                self._block(node.orelse, bucket=bucket, in_function=in_function)
                self._block(node.finalbody, bucket=bucket, in_function=in_function)
            elif isinstance(node, ast.With):
                self._block(node.body, bucket=bucket, in_function=in_function)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._block(node.body, bucket="deferred",
                            in_function=node.name)
            elif isinstance(node, ast.ClassDef):
                # A class body executes at import time: its imports are still
                # module-scope (a torch import here would block the import).
                self._block(node.body, bucket=bucket,
                            in_function=in_function or node.name)
            # a TYPE_CHECKING block: names are type-only, never executed
        # end for

    def as_dict(self) -> dict[str, Any]:
        return {
            "module": self.module,
            "hard": sorted(self.hard),
            "guarded": sorted(self.guarded),
            "type_only": sorted(self.type_only),
            "deferred": {k: sorted(v) for k, v in self.deferred.items()},
            "internal": sorted(self.internal),
        }


# ── namespace ────────────────────────────────────────────────────


def _public_surface(index: dict[str, Path]) -> dict[str, Any]:
    """Public class/function counts, top-level exports, subpackages."""
    classes = funcs = documented = 0
    per_module: dict[str, dict[str, int]] = {}
    for module, path in index.items():
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        c = f = 0
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                c += 1
                if ast.get_docstring(node):
                    documented += 1
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                f += 1
                if ast.get_docstring(node):
                    documented += 1
        classes += c
        funcs += f
        if c or f:
            per_module[module] = {"classes": c, "functions": f}

    init_path = index.get("isonome")
    declared: list[str] = []
    has_all = False
    if init_path is not None:
        tree = ast.parse(init_path.read_text())
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        declared.append(t.id)
                        if t.id == "__all__":
                            has_all = True
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                declared += [(a.asname or a.name.split(".")[0]) for a in node.names]
    exported = sorted({n for n in declared if not n.startswith("_")})
    total_pub = classes + funcs
    return {
        "python_files": len(index),
        "public_classes": classes,
        "public_functions": funcs,
        "docstring_coverage": round(documented / max(1, total_pub), 4),
        "top_level_exports": exported,
        "top_level_has_all": has_all,
        "per_module": per_module,
    }


def _entry_points(index: dict[str, Path], exports: list[str]) -> dict[str, Any]:
    """The two agent entry points a reader meets, and whether either is exported."""
    found: dict[str, dict[str, Any]] = {}
    reachable: list[str] = []
    for qual in ("isonome.core.agent.Agent", "isonome.agent.IsonomeAgent"):
        mod, _, cls = qual.rpartition(".")
        path = index.get(mod)
        present = False
        if path is not None:
            try:
                tree = ast.parse(path.read_text())
            except SyntaxError:
                tree = None
            if tree is not None:
                present = any(
                    isinstance(n, ast.ClassDef) and n.name == cls for n in tree.body
                )
        found[qual] = {"module": mod, "present": present}
        if present and cls in exports:
            reachable.append(cls)
    return {"agent_entry_points": found, "count": len(found),
            "reachable_from_top_level": reachable}


def _subpackages(pkg: Path) -> list[str]:
    return sorted(
        p.name for p in pkg.iterdir()
        if p.is_dir() and (p / "__init__.py").exists()
    )


# ── scaffold / extension / stability (cheap source reads) ────────


def _soma_urdf_default(pkg: Path) -> tuple[bool, str | None]:
    """(default is the ``""`` directory trap, the literal string or None).

    ``None`` is the post-DEP-045 default: no body declared until
    ``soma.urdf_path`` is set.
    """
    path = pkg / "core" / "config.py"
    if not path.exists():
        return False, None
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "SomaConfig":
            for sub in node.body:
                targets: list[str] = []
                value: ast.AST | None = None
                if isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
                    targets = [sub.target.id]
                    value = sub.value
                elif isinstance(sub, ast.Assign):
                    targets = [t.id for t in sub.targets if isinstance(t, ast.Name)]
                    value = sub.value
                if "urdf_path" in targets:
                    if isinstance(value, ast.Constant) and isinstance(value.value, str):
                        return value.value == "", value.value
                    return False, None
    return False, None


def _init_scaffold(cli_path: Path) -> dict[str, Any]:
    """Keys and urdf mentions of the ``init`` scaffold's INIT_FILES table."""
    if not cli_path.exists():
        return {"files": [], "file_count": 0, "urdf_dir_created": False,
                "urdf_mentioned_in_scaffold": False}
    tree = ast.parse(cli_path.read_text())
    files: list[str] = []
    body_text = ""
    for node in tree.body:
        if isinstance(node, ast.AnnAssign):
            target, value = node.target, node.value
            names = [target.id] if isinstance(target, ast.Name) else []
        elif isinstance(node, ast.Assign):
            names, value = [t.id for t in node.targets if isinstance(t, ast.Name)], node.value
        else:
            continue
        if "INIT_FILES" in names and isinstance(value, ast.Dict):
            for k, v in zip(value.keys, value.values):
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    files.append(k.value)
                if isinstance(v, ast.Constant) and isinstance(v.value, str):
                    body_text += v.value
    return {
        "files": files,
        "file_count": len(files),
        "urdf_dir_created": any(f.startswith("urdf") for f in files),
        "urdf_mentioned_in_scaffold": "urdf/robot.urdf" in body_text,
    }


def _layers_dir_readers(pkg: Path) -> tuple[list[str], int]:
    readers: list[str] = []
    occurrences = 0
    for path in sorted(pkg.rglob("*.py")):
        text = path.read_text()
        n = text.count("layers_dir")
        if n:
            occurrences += n
            readers.append(path.relative_to(pkg.parent).as_posix())
    return readers, occurrences


def _stability(root: Path, pkg: Path, proj: dict[str, Any]) -> dict[str, Any]:
    docs = {name: (root / name).exists() for name in _STABILITY_DOCS}
    docs["docs"] = (root / "docs").is_dir()
    wf_dir = root / ".github" / "workflows"
    workflows = sorted(p.name for p in wf_dir.glob("*")) if wf_dir.is_dir() else []
    init_path = pkg / "__init__.py"
    dunder = None
    if init_path.exists():
        tree = ast.parse(init_path.read_text())
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets
            ):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    dunder = node.value.value
    literals = sorted({v for v in (proj.get("version"), dunder) if v})
    return {
        "version_literals": literals,
        "pyproject_version": proj.get("version"),
        "package_version": dunder,
        "version_skew": len(literals) > 1,
        "stability_docs": docs,
        "stability_doc_count": sum(1 for v in docs.values() if v),
        "ci_workflows": workflows,
        "ci_workflow_count": len(workflows),
        "py_typed": (pkg / "py.typed").exists(),
    }


# ── entry point ──────────────────────────────────────────────────


def analyze(root: Path | str) -> dict[str, Any]:
    """Measure the six surfaces from ``root``'s source tree."""
    root = Path(root)
    pkg = root / "isonome"
    pyproject = root / "pyproject.toml"
    if not pkg.is_dir() or not pyproject.exists():
        return {"available": False, "root": str(root)}

    cfg = tomllib.loads(pyproject.read_text())
    proj = cfg.get("project", {})
    deps: list[str] = list(proj.get("dependencies", []))
    declared = sorted({_dep_name(d) for d in deps})
    extras: dict[str, list[str]] = {
        k: list(v) for k, v in (proj.get("optional-dependencies") or {}).items()
    }
    extra_names: dict[str, str] = {}
    for extra, specs in extras.items():
        for spec in specs:
            extra_names[_dep_name(spec)] = extra

    index: dict[str, Path] = {}
    scans: dict[str, _Scan] = {}
    for path in sorted(pkg.rglob("*.py")):
        module, is_pkg = _module_name(path.relative_to(pkg.parent))
        index[module] = path
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        scan = _Scan(module, is_pkg)
        scan.visit(tree)
        scans[module] = scan

    # third-party names at module scope, by name → modules
    third_party: dict[str, list[str]] = {}
    guarded: dict[str, list[str]] = {}
    type_only: dict[str, list[str]] = {}
    deferred: dict[str, list[str]] = {}
    for module, scan in scans.items():
        for name in scan.hard:
            third_party.setdefault(name, []).append(module)
        for name in scan.guarded:
            guarded.setdefault(name, []).append(module)
        for name in scan.type_only:
            type_only.setdefault(name, []).append(module)
        for name, sites in scan.deferred.items():
            for func, _line in sites:
                deferred.setdefault(name, []).append(f"{module}:{func}")

    undeclared = sorted(n for n in third_party if n not in declared)
    off_path = sorted({m for n in undeclared for m in third_party.get(n, [])})

    def closure(module: str) -> tuple[set[str], set[str]]:
        seen: set[str] = set()
        stack = [module]
        needs: set[str] = set()
        while stack:
            m = stack.pop()
            if m in seen or m not in scans:
                continue
            seen.add(m)
            scan = scans[m]
            needs |= set(scan.hard)
            for cand in scan.internal:
                if cand in index:
                    stack.append(cand)
        return needs, seen

    rows: list[dict[str, Any]] = []
    blocked: dict[str, list[str]] = {}
    importable: list[str] = []
    for module in PUBLIC_MODULES:
        needs, seen = closure(module)
        missing = sorted(n for n in needs if n not in declared)
        if missing:
            blocked[module] = missing
        else:
            importable.append(module)
        own = scans.get(module)
        rows.append({
            "module": module,
            "module_scope": sorted(own.hard) if own else [],
            "closure": sorted(needs),
            "internal_modules": len(seen),
            "blocked": missing,
            "status": "blocked" if missing else "ok",
        })

    surface = _public_surface(index)
    urdf_flag, urdf_literal = _soma_urdf_default(pkg)
    scaffold = _init_scaffold(pkg / "cli.py")
    readers, occurrences = _layers_dir_readers(pkg)
    stability = _stability(root, pkg, proj)
    entry = _entry_points(index, surface["top_level_exports"])
    entry_groups = sorted((proj.get("entry-points") or {}).keys())

    flags = {
        # DEP-044 is about the public surface: a public module whose closure
        # needs an undeclared name cannot import on the declared install.
        "dep044": bool(blocked),
        "dep045": bool(urdf_flag or (scaffold["urdf_mentioned_in_scaffold"]
                                     and not scaffold["urdf_dir_created"])),
        "dep046": bool(not entry_groups or len(readers) <= 1),
        "dep047": bool(stability["version_skew"] or stability["stability_doc_count"] == 0
                       or stability["ci_workflow_count"] == 0),
    }

    return {
        "available": True,
        "root": str(root),
        "measured_by": "ast",
        "declared_dependencies": deps,
        "declared_dependency_names": declared,
        "extras": extras,
        "extra_available": extra_names,
        "public_modules": list(PUBLIC_MODULES),
        "importable_under_declared_deps": importable,
        "importable_count": len(importable),
        "blocked": blocked,
        "module_scope_third_party": {k: sorted(v) for k, v in sorted(third_party.items())},
        "undeclared_module_scope": undeclared,
        "off_path_undeclared_modules": off_path,
        "guarded_third_party": {k: sorted(v) for k, v in sorted(guarded.items())},
        "type_only_third_party": {k: sorted(v) for k, v in sorted(type_only.items())},
        "deferred_third_party": {k: sorted(v) for k, v in sorted(deferred.items())},
        "rows": rows,
        "namespace": surface,
        "subpackages": _subpackages(pkg),
        "entry_points": entry,
        "extension": {
            "entry_point_groups": entry_groups,
            "layers_dir_references": occurrences,
            "layers_dir_readers": readers,
            "layers_dir_read_by_runtime": len(readers) > 1,
        },
        "scaffold": {
            **scaffold,
            "soma_urdf_default": urdf_literal,
            "urdf_default_is_directory": urdf_flag,
        },
        "stability": stability,
        "console_scripts": sorted((proj.get("scripts") or {}).keys()),
        "python_requires": proj.get("requires-python"),
        "flags": flags,
    }
