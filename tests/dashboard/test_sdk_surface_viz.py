"""Tests for the SDK SURFACE · INSTALL CLOSURE dashboard panel (topic 3.1).

The panel is the dashboard's read of the developer surface of the package:
what a clean install can import, what the namespace exports, what the
scaffold writes, what can be extended, and how stable the version is.

  DEP-044  RESOLVED (iteration-056): numpy is declared and torch is a
           call-time import, so all 13 public modules import on the declared
           install.  The panel measures that from the AST — the module-scope
           third-party imports of each public module plus everything it
           transitively reaches inside isonome — and it can fail again: a
           module-scope ``import torch`` on a public path drops the closure.
  DEP-045  RESOLVED (iteration-057): SomaConfig.urdf_path defaults to None
           (no body declared; MissingURDFError names the key) and the init
           scaffold writes urdf/robot.urdf.  The panel measures both: the
           default literal and whether the scaffold's INIT_FILES carry a
           urdf/ entry.
  DEP-046  OPEN: no entry-point group, layers_dir read by nothing but config.
  DEP-047  OPEN: version literals 0.2.0 / 0.1.0, no stability doc, no CI.

The static numbers are pinned against the subprocess probe
(``examples/sdk_surface_probe.py``): the same 13 modules, the same namespace
counts (107 files, 235 classes, 28 functions, 0.8707 docstring coverage).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard import sdk_surface  # noqa: E402
from dashboard.sdk_surface import PUBLIC_MODULES, analyze  # noqa: E402
from dashboard.server import (  # noqa: E402
    _SDK_SURFACE_CACHE,
    _sdk_surface_state,
    extract_agent_state,
)
from isonome.agent import IsonomeAgent  # noqa: E402

_DASHBOARD_HTML = _PROJECT_ROOT / "dashboard" / "index.html"
_PROBE = _PROJECT_ROOT / "examples" / "sdk_surface_probe.py"

_NODE_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");

const html = fs.readFileSync(process.argv[2], "utf8");
const payload = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const start = html.indexOf("<script>") + "<script>".length;
const end = html.lastIndexOf("</script>");
const code = html.slice(start, end);

const els = new Map();
function makeEl(id) {
  const el = {
    id: id, innerHTML: "", className: "", style: {}, children: [],
    classList: { add() {}, remove() {}, toggle() {} },
    appendChild() {}, addEventListener() {},
    querySelectorAll() { return []; }, querySelector() { return null; },
    getContext() { return null; },
    getBoundingClientRect() { return { width: 0, height: 0, top: 0, left: 0 }; },
    setAttribute() {}, removeAttribute() {},
  };
  let text = "";
  Object.defineProperty(el, "textContent", {
    get() { return text; },
    set(v) { text = String(v); el.innerHTML = text; },
  });
  return el;
}
function get(id) { if (!els.has(id)) els.set(id, makeEl(id)); return els.get(id); }
const document = {
  getElementById: get, querySelector: (s) => get(s), querySelectorAll: () => [],
  createElement: (tag) => makeEl("created:" + tag), addEventListener() {},
  body: get("body"), documentElement: get("html"),
};
const sandbox = {
  document: document, console: console, fetch: () => new Promise(() => {}),
  setInterval: () => 0, setTimeout: () => 0, clearInterval: () => {},
  requestAnimationFrame: () => 0, navigator: { userAgent: "" },
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;
sandbox.self = sandbox;
vm.createContext(sandbox);
vm.runInContext(code, sandbox, { filename: "dashboard-inline.js" });
if (typeof sandbox.renderSdkSurface !== "function") {
  throw new Error("renderSdkSurface is not defined in index.html");
}
sandbox.renderSdkSurface(payload);
process.stdout.write(JSON.stringify({
  badge: get("sdk-badge").textContent,
  badgeClass: get("sdk-badge").className,
  modules: get("sdk-modules").textContent,
  importable: get("sdk-importable").textContent,
  blocked: get("sdk-blocked").textContent,
  declared: get("sdk-declared").textContent,
  undeclared: get("sdk-undeclared").textContent,
  offpath: get("sdk-offpath").textContent,
  deferred: get("sdk-deferred").textContent,
  files: get("sdk-files").textContent,
  classes: get("sdk-classes").textContent,
  funcs: get("sdk-funcs").textContent,
  doc: get("sdk-doc").textContent,
  exports: get("sdk-exports").textContent,
  subpkgs: get("sdk-subpkgs").textContent,
  scripts: get("sdk-scripts").textContent,
  entries: get("sdk-entries").textContent,
  vp: get("sdk-vp").textContent,
  vpkg: get("sdk-vpkg").textContent,
  vlit: get("sdk-vlit").textContent,
  docs: get("sdk-docs").textContent,
  ci: get("sdk-ci").textContent,
  pytyped: get("sdk-pytyped").textContent,
  epgroups: get("sdk-epgroups").textContent,
  layers: get("sdk-layers").textContent,
  urdf: get("sdk-urdf").textContent,
  scaffold: get("sdk-scaffold").textContent,
  warning: get("sdk-warning").textContent,
  warningDisplay: get("sdk-warning").style.display,
  flags: get("sdk-flags").innerHTML,
  thead: get("sdk-thead").innerHTML,
  tbody: get("sdk-tbody").innerHTML,
  note: get("sdk-note").textContent,
}));
"""


def _node_available() -> bool:
    return shutil.which("node") is not None


@pytest.fixture(scope="module")
def sdk() -> dict:
    return analyze(_PROJECT_ROOT)


@pytest.fixture(scope="module")
def probe_module():
    spec = importlib.util.spec_from_file_location("sdk_surface_probe_for_viz", _PROBE)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


# ── Install closure (DEP-044) ─────────────────────────────────────


class TestInstallClosure:
    def test_declared_install_declares_numpy_not_torch(self, sdk):
        assert "numpy" in sdk["declared_dependency_names"]
        assert "torch" not in sdk["declared_dependency_names"]
        assert "torch" in sdk["extra_available"]
        assert sdk["extra_available"]["torch"] == "vla"

    def test_all_thirteen_public_modules_import(self, sdk):
        assert sdk["importable_count"] == len(PUBLIC_MODULES) == 13
        assert sdk["blocked"] == {}
        assert sdk["importable_under_declared_deps"] == list(PUBLIC_MODULES)

    def test_dep044_flag_is_clear(self, sdk):
        assert sdk["flags"]["dep044"] is False

    def test_public_module_list_mirrors_the_probe(self, sdk, probe_module):
        assert list(PUBLIC_MODULES) == list(probe_module.PUBLIC_MODULES)

    def test_rows_agree_with_the_probe_totals(self, sdk):
        rows = sdk["rows"]
        assert [r["module"] for r in rows] == list(PUBLIC_MODULES)
        assert all(r["status"] == "ok" and r["blocked"] == [] for r in rows)
        # every public module's closure is a subset of the declared names
        declared = set(sdk["declared_dependency_names"])
        for r in rows:
            assert set(r["closure"]) <= declared, r["module"]

    def test_types_module_needs_numpy_at_module_scope(self, sdk):
        row = next(r for r in sdk["rows"] if r["module"] == "isonome.types")
        assert row["module_scope"] == ["numpy", "pydantic"]

    def test_undeclared_module_scope_is_off_the_public_path(self, sdk):
        """torch is imported at module scope, but only in lazy-reached modules."""
        assert sdk["undeclared_module_scope"] == ["torch"]
        off_path = sdk["off_path_undeclared_modules"]
        assert "isonome.core.layers.soma" in off_path
        assert not set(off_path) & set(PUBLIC_MODULES)
        # and the public closure is still clear: the two facts are separate
        assert sdk["flags"]["dep044"] is False
        assert sdk["blocked"] == {}

    def test_three_import_buckets_are_kept_apart(self, sdk):
        # type-only: the pydantic annotation fix from iteration-056
        assert "isonome.core.state" in sdk["type_only_third_party"]["torch"]
        # guarded: try/except optional deps
        assert "PIL" in sdk["guarded_third_party"]
        # deferred: call-time imports inside functions
        assert "isonome.cli" in " ".join(sdk["deferred_third_party"]["torch"])
        assert "torch" not in sdk["module_scope_third_party"].get("pydantic", [])

    def test_guarded_and_type_only_names_never_block(self, sdk):
        blocked_names = {n for r in sdk["rows"] for n in r["blocked"]}
        assert not blocked_names & set(sdk["guarded_third_party"])
        assert not blocked_names & set(sdk["type_only_third_party"])


# ── Namespace / scaffold / extension / stability ─────────────────


class TestOtherSurfaces:
    def test_namespace_counts_match_the_probe(self, sdk):
        ns = sdk["namespace"]
        assert ns["python_files"] == 111
        # DEP-076 (iteration-078): the duplicate EmergencyStop class in
        # core/layers/reflex.py is gone — one class, 247 → 246.
        # DEP-080 (iteration-079): DeliveryPolicy in core/safety.py — 246 → 247
        assert ns["public_classes"] == 247
        # 32 = 29 (DEP-058) + the 3 declaration builders in praxis/tools.py;
        # 33 adds validate_tool_args (DEP-068 P2); 34 adds derive_action_risk
        # (DEP-064, orchestrator.py). ToolDispatcher.validate is a method, not
        # a public function.
        assert ns["public_functions"] == 34
        assert ns["docstring_coverage"] == pytest.approx(0.879, abs=1e-4)
        assert ns["top_level_exports"] == ["SERIALIZATION_SCHEMA_VERSION"]
        assert ns["top_level_has_all"] is False

    def test_two_agent_entry_points_neither_exported(self, sdk):
        ep = sdk["entry_points"]
        assert ep["count"] == 2
        assert all(v["present"] for v in ep["agent_entry_points"].values())
        assert ep["reachable_from_top_level"] == []

    def test_scaffold_writes_the_urdf_and_default_is_none(self, sdk):
        sc = sdk["scaffold"]
        assert sc["soma_urdf_default"] is None
        assert sc["urdf_default_is_directory"] is False
        assert sc["urdf_mentioned_in_scaffold"] is True
        assert sc["urdf_dir_created"] is True
        assert sc["file_count"] == 11
        assert sdk["flags"]["dep045"] is False

    def test_layers_dir_is_declared_but_unread(self, sdk):
        ext = sdk["extension"]
        assert ext["layers_dir_readers"] == ["isonome/core/config.py"]
        assert ext["layers_dir_read_by_runtime"] is False
        assert ext["entry_point_groups"] == []
        assert sdk["console_scripts"] == ["isonome"]
        assert sdk["flags"]["dep046"] is True

    def test_version_literals_agree_and_no_stability_docs(self, sdk):
        st = sdk["stability"]
        assert st["version_literals"] == ["0.2.0"]
        assert st["pyproject_version"] == "0.2.0"
        assert st["package_version"] == "0.2.0"
        assert st["version_skew"] is False
        assert st["stability_doc_count"] == 0
        assert st["ci_workflow_count"] == 0
        assert st["py_typed"] is False
        assert sdk["flags"]["dep047"] is True

    def test_subpackages(self, sdk):
        assert sdk["subpackages"] == [
            "bridge", "cognition", "core", "equilibrium", "llm", "mneme",
            "praxis", "presets", "safety", "sim", "types", "utils",
        ]


# ── Properties of the measurement itself ─────────────────────────


class TestMeasurement:
    def test_analysis_is_read_only(self, sdk):
        targets = [
            _PROJECT_ROOT / "pyproject.toml",
            _PROJECT_ROOT / "isonome" / "__init__.py",
            _PROJECT_ROOT / "isonome" / "cli.py",
            _PROJECT_ROOT / "isonome" / "core" / "config.py",
        ]
        before = {p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
                  for p in targets}
        analyze(_PROJECT_ROOT)
        after = {p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
                 for p in targets}
        assert after == before

    def test_missing_tree_reports_unavailable(self, tmp_path):
        res = analyze(tmp_path)
        assert res["available"] is False

    def test_analyze_is_deterministic(self, sdk):
        again = analyze(_PROJECT_ROOT)
        assert json.dumps(again, sort_keys=True) == json.dumps(sdk, sort_keys=True)

    def test_state_is_cached_per_root(self):
        _SDK_SURFACE_CACHE.clear()
        first = _sdk_surface_state()
        second = _sdk_surface_state()
        assert first is second
        assert first["importable_count"] == 13
        _SDK_SURFACE_CACHE.clear()

    def test_live_agent_state_carries_the_block(self):
        _SDK_SURFACE_CACHE.clear()
        agent = IsonomeAgent(name="sdk-viz")
        state = extract_agent_state(agent)
        block = state.get("sdk_surface")
        assert block is not None and block["available"] is True
        assert block["importable_count"] == 13
        assert block["flags"]["dep044"] is False
        assert len(block["rows"]) == 13
        _SDK_SURFACE_CACHE.clear()


# ── The panel exists in the page ──────────────────────────────────


class TestPanelMarkup:
    def test_panel_and_ids_are_present(self):
        html = _DASHBOARD_HTML.read_text()
        assert 'id="sdk-panel"' in html
        assert "SDK SURFACE \u00b7 INSTALL CLOSURE" in html
        for ident in ("sdk-badge", "sdk-summary", "sdk-warning", "sdk-flags",
                      "sdk-thead", "sdk-tbody", "sdk-note"):
            assert f'id="{ident}"' in html, ident

    def test_render_is_wired_into_the_tick(self):
        html = _DASHBOARD_HTML.read_text()
        assert "renderSdkSurface(state);" in html
        assert "function renderSdkSurface(state)" in html


# ── Headless render (node) ────────────────────────────────────────


def _render(payload: dict) -> dict:
    if not _node_available():
        pytest.skip("node is not available")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        harness = Path(tmp) / "harness.js"
        harness.write_text(_NODE_HARNESS)
        data = Path(tmp) / "payload.json"
        data.write_text(json.dumps(payload))
        proc = subprocess.run(
            ["node", str(harness), str(_DASHBOARD_HTML), str(data)],
            capture_output=True, text=True, timeout=60,
        )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout)


@pytest.fixture(scope="module")
def live_payload() -> dict:
    return {"sdk_surface": analyze(_PROJECT_ROOT)}


class TestRender:
    def test_panel_renders_thirteen_of_thirteen(self, live_payload):
        out = _render(live_payload)
        assert out["badge"] == "13/13 IMPORT"
        assert out["importable"] == "13/13"
        assert out["modules"] == "13"
        assert out["blocked"] == "0"
        assert out["declared"] == "numpy pydantic rich typer"
        assert out["undeclared"] == "torch"
        assert out["offpath"] == "15"
        assert "isonome.types" in out["tbody"]
        assert "IMPORT" in out["tbody"]

    def test_dep044_and_dep045_cleared_two_open_chips(self, live_payload):
        out = _render(live_payload)
        assert "CLEAR \u00b7 DEP-044" in out["flags"]
        assert "CLEAR \u00b7 DEP-045" in out["flags"]
        assert "CLEAR \u00b7 DEP-046" not in out["flags"]
        assert "DEP-046" in out["flags"]
        assert "DEP-047" in out["flags"]
        assert out["flags"].count("credit-flag-clear") == 2
        assert out["flags"].count("credit-flag-active") == 2

    def test_warnings_name_the_two_open_defects(self, live_payload):
        out = _render(live_payload)
        assert out["warningDisplay"] == "block"
        assert "DEP-045" not in out["warning"]
        assert "DEP-046" in out["warning"]
        assert "DEP-047" in out["warning"]
        assert "INSTALL CLOSURE" not in out["warning"]

    def test_off_path_torch_is_reported_without_failing_the_closure(self, live_payload):
        out = _render(live_payload)
        assert "UNDECLARED AT MODULE SCOPE: torch" in out["warning"]
        assert "off-path module(s)" in out["warning"]

    def test_namespace_row(self, live_payload):
        out = _render(live_payload)
        assert out["files"] == "111"
        assert out["classes"] == "247"
        assert out["funcs"] == "34"
        assert out["doc"] == "88%"
        assert out["exports"] == "SERIALIZATION_SCHEMA_VERSION"
        assert out["subpkgs"] == "12"
        assert out["scripts"] == "isonome"
        assert out["entries"] == "2 (0 exported)"

    def test_stability_row(self, live_payload):
        out = _render(live_payload)
        assert out["vp"] == "0.2.0"
        assert out["vpkg"] == "0.2.0"
        assert out["vlit"] == "0.2.0"
        assert out["docs"] == "0"
        assert out["ci"] == "0"
        assert out["pytyped"] == "NO"
        assert out["epgroups"] == "0"
        assert out["layers"] == "1 (1 refs)"
        assert out["urdf"] == "unset (None)"
        assert out["scaffold"] == "11"

    def test_blocked_public_module_renders_the_defect(self, live_payload):
        payload = json.loads(json.dumps(live_payload))
        s = payload["sdk_surface"]
        s["blocked"] = {"isonome.safety": ["torch"]}
        s["importable_count"] = 12
        s["importable_under_declared_deps"] = [m for m in s["importable_under_declared_deps"]
                                               if m != "isonome.safety"]
        s["flags"]["dep044"] = True
        for row in s["rows"]:
            if row["module"] == "isonome.safety":
                row["blocked"] = ["torch"]
                row["status"] = "blocked"
                row["closure"] = sorted(row["closure"] + ["torch"])
        out = _render(payload)
        assert out["badge"] == "12/13 IMPORT \u00b7 BLOCKED"
        assert "desc-over" in out["badgeClass"]
        assert "INSTALL CLOSURE (DEP-044)" in out["warning"]
        assert "BLOCKED" in out["tbody"]

    def test_missing_block_renders_no_data(self):
        out = _render({"sdk_surface": None})
        assert out["badge"] == "NO DATA"
        assert out["note"] == "No sdk_surface block in this tick."
        assert out["tbody"] == ""
        assert out["flags"] == ""

    def test_missing_source_tree_renders_no_source_tree(self):
        out = _render({"sdk_surface": {"available": False, "root": "/nowhere"}})
        assert out["badge"] == "NO SOURCE TREE"
        assert "No isonome/ package" in out["note"]