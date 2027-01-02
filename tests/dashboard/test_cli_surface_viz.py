"""Tests for the CLI SURFACE · DEVELOPER FRONT DOOR dashboard panel (topic 4.3).

The panel is the dashboard's read of the ``isonome`` command line as a
developer contract: the command tree, how much of it is documented in
``--help``, whether stdout is a machine channel, what the exit codes promise,
whether completion and plugins exist, and whether the CLI is mentioned where a
user reads.  ``dashboard/cli_surface.py`` measures all of it from the AST plus
README/PRD/tests (milliseconds, no subprocess); ``examples/cli_surface_probe.py``
measures the same surface with real invocations (cells A..H).  These tests pin
the static numbers to the probe's own numbers so the panel cannot drift.

  DEP-052  RESOLVED (iteration-060): eager root ``--version`` + epilog +
           README CLI section; the flag fires again on a missing flag or a
           version skew.
  DEP-053  OPEN: 3 of 8 commands emit JSON on stdout, 5 prose, 0 mixed, no
           --json / --format / --output option.
  DEP-054  OPEN: 7 args + 8 options undocumented, 0 examples, 1 choice option
           described in help as ``ros2 | mqtt | serial | http`` on a plain str.
  DEP-055  OPEN: 0 entry-point groups besides console_scripts, 0 discovery
           calls, stale isonome.egg-info 0.1.0 shadows 0.2.0 on repo-first path.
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

from dashboard.cli_surface import LEAF_PATHS, analyze
from dashboard.server import (
    _CLI_SURFACE_CACHE,
    _cli_surface_state,
    extract_agent_state,
)
from isonome.agent import IsonomeAgent

_DASHBOARD_HTML = _PROJECT_ROOT / "dashboard" / "index.html"
_PROBE = _PROJECT_ROOT / "examples" / "cli_surface_probe.py"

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
if (typeof sandbox.renderCliSurface !== "function") {
  throw new Error("renderCliSurface is not defined in index.html");
}
sandbox.renderCliSurface(payload);
process.stdout.write(JSON.stringify({
  badge: get("cli-badge").textContent,
  badgeClass: get("cli-badge").className,
  commands: get("cli-commands").textContent,
  groups: get("cli-groups").textContent,
  args: get("cli-args").textContent,
  opts: get("cli-opts").textContent,
  examples: get("cli-examples").textContent,
  helpchars: get("cli-helpchars").textContent,
  exitcodes: get("cli-exitcodes").textContent,
  jsoncmds: get("cli-jsoncmds").textContent,
  prosecmds: get("cli-prosecmds").textContent,
  mixed: get("cli-mixed").textContent,
  filejson: get("cli-filejson").textContent,
  jsonflag: get("cli-jsonflag").textContent,
  docsurl: get("cli-docsurl").textContent,
  exittable: get("cli-exittable").textContent,
  readme: get("cli-readme").textContent,
  prd: get("cli-prd").textContent,
  helpasserts: get("cli-helpasserts").textContent,
  clitests: get("cli-clitests").textContent,
  version: get("cli-version").textContent,
  epgroups: get("cli-epgroups").textContent,
  addtyper: get("cli-addtyper").textContent,
  decorators: get("cli-decorators").textContent,
  choices: get("cli-choices").textContent,
  egg: get("cli-egg").textContent,
  shellarg: get("cli-shellarg").textContent,
  warning: get("cli-warning").textContent,
  warningDisplay: get("cli-warning").style.display,
  flags: get("cli-flags").innerHTML,
  thead: get("cli-thead").innerHTML,
  tbody: get("cli-tbody").innerHTML,
  note: get("cli-note").textContent,
}));
"""


def _node_available() -> bool:
    return shutil.which("node") is not None


@pytest.fixture(scope="module")
def cli() -> dict:
    return analyze(_PROJECT_ROOT)


@pytest.fixture(scope="module")
def probe_module():
    spec = importlib.util.spec_from_file_location("cli_surface_probe_for_viz", _PROBE)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


# ── Command tree vs the probe (cell A) ────────────────────────────


class TestTreeMatchesProbe:
    def test_leaf_paths_mirror_the_probe(self, cli, probe_module):
        assert list(LEAF_PATHS) == list(probe_module.LEAF_PATHS)
        # both are the same eight command paths (probe walks Typer, panel walks AST)
        assert sorted(cli["leaf_commands"]) == sorted(probe_module.LEAF_PATHS)

    def test_totals_match_cell_a(self, cli, probe_module):
        cell = probe_module.tree_cell()
        assert cli["command_count"] == cell["command_count"] == 8
        assert cli["groups"] == cell["groups"] == ["cache"]
        assert cli["arguments_total"] == cell["arguments_total"] == 9
        # 29 in DEP-058: cache lookup --revision / --include-uncertified
        # 31 in DEP-070: cache lookup --max-age / --allow-stale
        assert cli["options_total"] == cell["options_total"] == 31
        assert cli["options_with_short"] == cell["options_with_short"] == 19
        assert cli["options_with_default"] == cell["options_with_default"] == 24
        assert cli["options_required"] == cell["options_required"] == 1
        assert cli["flags_total"] == cell["flags_total"] == 3
        assert cli["commands_with_examples"] == cell["commands_with_examples"] == 0
        assert sorted(cli["arguments_missing_help"]) == sorted(cell["arguments_missing_help"])
        assert sorted(cli["options_missing_help"]) == sorted(cell["options_missing_help"])

    def test_help_chars_match_per_command(self, cli, probe_module):
        probe_nodes = {n["path"]: n for n in probe_module._nodes() if not n["is_group"]}
        assert set(probe_nodes) == set(cli["leaf_commands"])
        for cmd in cli["commands"]:
            assert cmd["help_chars"] == probe_nodes[cmd["path"]]["help_chars"], cmd["path"]
        assert cli["help_chars_total"] == 1481
        assert cli["commands_with_docstring"] == 8

    def test_root_surface(self, cli):
        root = cli["root_surface"]
        assert root["version_flag"] is True
        assert root["option_tokens"] == ["--version"]
        assert root["json_flag"] is False
        assert root["dry_run_flag"] is False
        assert root["quiet_flag"] is False
        assert root["no_color_flag"] is False
        assert root["help_has_docs_url"] is True
        assert root["help_mentions_exit_codes"] is True
        assert root["no_args_is_help"] is False
        assert root["completion_shell_argument"] is False
        assert root["show_completion_implicit"] is True
        # DEP-054 (iteration-062): exit codes resolve through the EXIT_* table
        # and the _fail(message, CODE) helper, per command
        assert cli["exit_code_literals"] == [1, 3, 4, 5]
        by_path = {c["path"]: c["exit_codes"] for c in cli["commands"]}
        assert by_path == {
            "init": [5],
            "sim": [3],
            "run": [3],
            "deploy": [1, 3, 5],
            "calibrate": [1, 3],
            "cache lookup": [4],
            "cache put": [1, 3],
            "cache list": [],  # a listing cannot fail on a miss
        }


# ── Machine channel vs the probe (cell D, static half) ────────────


class TestMachineChannel:
    def test_command_io_matches_the_probe_ast_scan(self, cli, probe_module):
        assert cli["io"]["command_io"] == probe_module._command_io()

    def test_three_json_five_prose_no_mixed(self, cli):
        io = cli["io"]
        assert io["commands_emitting_json_on_stdout"] == ["cache_list", "cache_lookup", "calibrate"]
        assert io["commands_emitting_json_on_stdout_count"] == 3
        assert io["commands_echoing_text_on_stdout_count"] == 5
        assert io["commands_mixing_prose_and_json_on_stdout"] == []
        assert io["commands_writing_json_to_a_file"] == ["deploy"]

    def test_no_json_flag_declared_anywhere(self, cli):
        tokens = [t for c in cli["commands"] for p in c["params"] for t in p["opts"]]
        assert "--json" not in tokens
        assert "--format" not in tokens
        assert "--output" not in tokens
        assert "--quiet" not in tokens


# ── Discoverability / extension / version vs the probe (E, G) ─────


class TestDocsAndExtension:
    def test_docs_numbers_match_cell_e(self, cli, probe_module):
        docs = cli["docs"]
        cell = probe_module.docs_cell()
        assert docs["readme_mention_total"] == cell["readme_mention_total"] == 8
        assert docs["readme_mentions_per_command"] == cell["readme_mentions_per_command"]
        assert docs["readme_mentions_cli_word"] == cell["readme_mentions_cli_word"] == 1
        assert docs["prd_mention_total"] == cell["prd_mention_total"] == 4
        assert docs["docs_directories"] == cell["docs_directories"] == []
        assert docs["man_page_files"] == cell["man_page_files"] == []
        assert docs["tests_asserting_help_text"] == cell["tests_asserting_help_text"] == 6
        assert docs["cli_test_functions"] == cell["cli_test_functions"] == 24

    def test_suite_count_excludes_the_panel_and_probe_tests(self, cli, probe_module):
        """Both artefact test files mention --help; counting them inflates."""
        assert cli["docs"]["tests_asserting_help_text"] == 6
        assert cli["docs"]["tests_asserting_help_text"] == (
            probe_module.docs_cell()["tests_asserting_help_text"]
        )
        own = Path(__file__).read_text(encoding="utf-8")
        assert own.count("--help") >= 3  # this file would move the number if counted

    def test_version_literals_agree(self, cli, probe_module):
        assert cli["versions"]["pyproject_version"] == "0.2.0"
        assert cli["versions"]["package_version"] == "0.2.0"
        assert cli["versions"]["version_skew"] is False
        assert cli["versions"]["pyproject_version"] == probe_module.docs_cell()["pyproject_version"]

    def test_extension_static_numbers_match_cell_g(self, cli, probe_module):
        ext = cli["extension"]
        cell = probe_module.plugins_cell()
        assert ext["entry_point_groups"] == cell["non_console_entry_point_groups"] == []
        assert ext["console_scripts"] == ["isonome"]
        assert ext["declared_in_pyproject"] is cell["declared_in_pyproject"] is False
        assert ext["dynamic_discovery_calls_in_package"] == cell["dynamic_discovery_calls_in_package"] == 0
        assert ext["add_typer_call_sites"] == cell["add_typer_call_sites"] == 1
        assert ext["static_command_decorators"] == cell["static_command_decorators"] == 8
        assert ext["enum_literal_or_choice_types_in_cli"] == 2
        assert ext["choices_enforced"] is True
        assert ext["error_sites"]["raw_stderr_echoes"] == 0
        assert ext["checkout_shadow_egg_info_present"] is True
        assert ext["checkout_shadow_egg_info_version"] == "0.1.0"

    def test_protocol_is_an_enforced_enum_not_a_help_string(self, cli, probe_module):
        ext = cli["extension"]
        assert ext["choice_valued_options"] == []
        assert ext["enforced_choice_options"] == [
            {
                "command": "deploy",
                "option": "protocol",
                "tokens": ["--protocol"],
                "annotation": "Protocol",
                "choices": ["ros2", "mqtt", "serial", "http"],
            }
        ]
        cell = probe_module.plugins_cell()
        assert cell["enforced_choice_option_count"] == 1
        assert cell["choices_enforced"] is True


# ── Defect flags ──────────────────────────────────────────────────


class TestFlags:
    def test_dep052_is_clear(self, cli):
        assert cli["flags"]["dep052"] is False

    def test_dep053_and_dep055_are_open_dep054_is_clear(self, cli):
        assert cli["flags"]["dep053"] is True
        assert cli["flags"]["dep054"] is False
        assert cli["flags"]["dep055"] is True

    def test_dep054_fires_when_the_choice_set_is_a_help_string(self, tmp_path):
        """The analyzer can falsify itself: plain `str` + a `a | b` help → fires."""
        pkg = tmp_path / "isonome"
        pkg.mkdir()
        (pkg / "__init__.py").write_text('__version__ = "0.2.0"\n')
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nname = "isonome"\nversion = "0.2.0"\n'
        )
        (pkg / "cli.py").write_text(
            "import typer\napp = typer.Typer()\n\n"
            "@app.command()\ndef go(\n"
            "    mode: str = typer.Option('a', '--mode', help='Mode: a | b'),\n"
            ") -> None:\n    \'\'\'Go.\'\'\'\n"
            "    if mode:\n        raise typer.Exit(1)\n"
        )
        res = analyze(tmp_path)
        assert res["flags"]["dep054"] is True

    def test_dep052_fires_on_missing_version_flag(self, tmp_path):
        """The analyzer can falsify itself: drop --version and the flag flips."""
        pkg = tmp_path / "isonome"
        pkg.mkdir()
        (pkg / "__init__.py").write_text('__version__ = "0.2.0"\n')
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nname = "isonome"\nversion = "0.2.0"\n'
        )
        (pkg / "cli.py").write_text(
            "import typer\napp = typer.Typer()\n\n"
            "@app.command()\ndef ping(x: str = typer.Option('a', '--x', help='x')) -> None:\n"
            "    '''Ping. Example: isonome ping --json'''\n"
            "    typer.echo(document)\n"
        )
        res = analyze(tmp_path)
        assert res["available"] is True
        assert res["root_surface"]["version_flag"] is False
        assert res["flags"]["dep052"] is True

    def test_dep053_clears_with_a_declared_json_flag(self, tmp_path):
        pkg = tmp_path / "isonome"
        pkg.mkdir()
        (pkg / "__init__.py").write_text('__version__ = "0.2.0"\n')
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nname = "isonome"\nversion = "0.2.0"\n'
            '[project.entry-points."isonome.commands"]\nfoo = "x:y"\n'
        )
        (pkg / "cli.py").write_text(
            "import json\nimport typer\napp = typer.Typer()\n\n"
            "@app.command()\ndef ping(\n"
            "    x: str = typer.Option('a', '--x', help='x'),\n"
            "    as_json: bool = typer.Option(False, '--json', help='json'),\n"
            ") -> None:\n    '''Ping. Example: isonome ping --json'''\n"
            "    typer.echo(json.dumps({'x': x}))\n"
        )
        res = analyze(tmp_path)
        # a declared --json option + no mixed stdout clears DEP-053; the
        # entry-point group clears DEP-055's first half (no egg-info here)
        assert res["flags"]["dep053"] is False
        assert res["flags"]["dep055"] is False
        # the synthetic source declares no choice set, no _fail and no exit
        # codes: DEP-054 stays active there, which is the point of the flag
        assert res["flags"]["dep054"] is True

    def test_missing_cli_reports_unavailable(self, tmp_path):
        res = analyze(tmp_path)
        assert res["available"] is False


# ── Properties of the measurement itself ─────────────────────────


class TestMeasurement:
    def test_analysis_is_read_only(self, cli):
        targets = [
            _PROJECT_ROOT / "pyproject.toml",
            _PROJECT_ROOT / "README.md",
            _PROJECT_ROOT / "isonome" / "cli.py",
            _PROJECT_ROOT / "isonome" / "__init__.py",
        ]
        before = {p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
                  for p in targets}
        analyze(_PROJECT_ROOT)
        after = {p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
                 for p in targets}
        assert after == before

    def test_analyze_is_deterministic(self, cli):
        again = analyze(_PROJECT_ROOT)
        assert json.dumps(again, sort_keys=True) == json.dumps(cli, sort_keys=True)

    def test_state_is_cached_per_root(self):
        _CLI_SURFACE_CACHE.clear()
        first = _cli_surface_state()
        second = _cli_surface_state()
        assert first is second
        assert first["command_count"] == 8
        _CLI_SURFACE_CACHE.clear()

    def test_live_agent_state_carries_the_block(self):
        _CLI_SURFACE_CACHE.clear()
        agent = IsonomeAgent(name="cli-viz")
        state = extract_agent_state(agent)
        block = state.get("cli_surface")
        assert block is not None and block["available"] is True
        assert block["command_count"] == 8
        assert block["flags"]["dep052"] is False
        assert block["flags"]["dep053"] is True
        _CLI_SURFACE_CACHE.clear()


# ── The panel exists in the page ──────────────────────────────────


class TestPanelMarkup:
    def test_panel_and_ids_are_present(self):
        html = _DASHBOARD_HTML.read_text()
        assert 'id="cli-panel"' in html
        assert "CLI SURFACE \u00b7 DEVELOPER FRONT DOOR" in html
        for ident in ("cli-badge", "cli-summary", "cli-warning", "cli-flags",
                      "cli-thead", "cli-tbody", "cli-note", "cli-channel-summary",
                      "cli-docs-summary", "cli-ext-summary"):
            assert f'id="{ident}"' in html, ident

    def test_render_is_wired_into_the_tick(self):
        html = _DASHBOARD_HTML.read_text()
        assert "renderCliSurface(state);" in html
        assert "function renderCliSurface(state)" in html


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
            capture_output=True, text=True, timeout=60, check=False,
        )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout)


@pytest.fixture(scope="module")
def live_payload() -> dict:
    return {"cli_surface": analyze(_PROJECT_ROOT)}


class TestRender:
    def test_summary_rows(self, live_payload):
        out = _render(live_payload)
        assert out["badge"] == "8 CMDS \u00b7 15 UNDOC"
        assert "desc-over" in out["badgeClass"]
        assert out["commands"] == "8"
        assert out["groups"] == "cache"
        assert out["args"] == "2/9"
        assert out["opts"] == "23/31"
        assert out["examples"] == "0"
        assert out["helpchars"] == "1481"
        assert out["exitcodes"] == "1 / 3 / 4 / 5"
        assert out["jsoncmds"] == "3"
        assert out["prosecmds"] == "5"
        assert out["mixed"] == "0"
        assert out["filejson"] == "1"
        assert out["jsonflag"] == "NO"
        assert out["docsurl"] == "YES"
        assert out["exittable"] == "YES"
        assert out["readme"] == "8/8"
        assert out["prd"] == "4"
        assert out["helpasserts"] == "6"
        assert out["clitests"] == "24"
        assert out["version"] == "0.2.0 = 0.2.0"
        assert out["epgroups"] == "0"
        assert out["addtyper"] == "1"
        assert out["decorators"] == "8"
        assert out["choices"] == "1 enforced"
        assert out["egg"] == "0.1.0"
        assert out["shellarg"] == "NO"

    def test_dep052_and_dep054_cleared_and_two_open_chips(self, live_payload):
        out = _render(live_payload)
        assert "CLEAR \u00b7 DEP-052" in out["flags"]
        assert "CLEAR \u00b7 DEP-054" in out["flags"]
        assert "CLEAR \u00b7 DEP-053" not in out["flags"]
        assert "DEP-053" in out["flags"]
        assert "DEP-055" in out["flags"]
        assert out["flags"].count("credit-flag-clear") == 2
        assert out["flags"].count("credit-flag-active") == 2

    def test_warnings_name_the_three_open_defects(self, live_payload):
        out = _render(live_payload)
        assert out["warningDisplay"] == "block"
        assert "DEP-052" not in out["warning"]
        assert "MACHINE CHANNEL (DEP-053)" in out["warning"]
        assert "3 of 8 commands emit JSON on stdout" in out["warning"]
        assert "HELP (DEP-054)" not in out["warning"]
        assert "EXTENSION (DEP-055)" in out["warning"]
        assert "isonome.egg-info 0.1.0 shadows 0.2.0" in out["warning"]

    def test_table_has_one_row_per_command_with_channel(self, live_payload):
        out = _render(live_payload)
        assert "Command" in out["thead"]
        assert "Channel" in out["thead"]
        for path in ("init", "sim", "run", "deploy", "calibrate",
                     "cache lookup", "cache put", "cache list"):
            assert path in out["tbody"], path
        assert out["tbody"].count("<tr>") == 8
        assert "JSON" in out["tbody"]
        assert "PROSE" in out["tbody"]
        assert "FILE JSON" in out["tbody"]
        # cache list / lookup / calibrate are the JSON-on-stdout commands
        assert "credit-ok" in out["tbody"]

    def test_dep052_regression_renders_the_warning(self, live_payload):
        payload = json.loads(json.dumps(live_payload))
        payload["cli_surface"]["flags"]["dep052"] = True
        payload["cli_surface"]["root_surface"]["version_flag"] = False
        payload["cli_surface"]["versions"]["version_skew"] = True
        out = _render(payload)
        assert "VERSION (DEP-052)" in out["warning"]
        assert "skew" in out["warning"]

    def test_missing_block_renders_no_data(self):
        out = _render({"cli_surface": None})
        assert out["badge"] == "NO DATA"
        assert out["note"] == "No cli_surface block in this tick."
        assert out["tbody"] == ""
        assert out["flags"] == ""

    def test_missing_source_tree_renders_no_source_tree(self):
        out = _render({"cli_surface": {"available": False, "root": "/nowhere"}})
        assert out["badge"] == "NO SOURCE TREE"
        assert "No isonome/cli.py" in out["note"]