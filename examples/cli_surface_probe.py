"""Probe: the isonome CLI surface — help, exit codes, machine-readable output, plugins.

Research topic 4.3 (CLI tool design + documentation systems).  The CLI is the
developer surface with the shortest path to a new user and the one an agent
calls when no MCP server exists.  This probe asks the measurable questions:
*what does the command tree look like, is help an actual reference document,
are exit codes and streams a contract, is there a machine-readable channel, is
the CLI documented anywhere a user reads, does completion work on subcommands,
can a third party add a command, and how fast does it start.*

Read-only: the only side effects are files written under a temporary
directory that is cleaned up.

Eight cells:

  A tree     — the command tree walked from the Typer app: leaf commands,
               arguments, options, which have help text / defaults / short
               flags, examples, root-level flags (``--version``, ``--json``,
               ``--dry-run``, ``--quiet``).
  B help     — help as a document: per-command help length, missing option
               help, behaviour with no arguments, ``isonome help``, whether a
               scaffold names the next command, whether exit codes are documented.
  C exit     — exit codes and stream discipline across 12 invocations (success,
               usage errors, missing file, existing target, cache miss):
               which codes are used, whether errors go to stderr, whether any
               error is written to stdout, whether unknown commands get a
               suggestion.
  D json     — the machine-readable channel: which commands emit JSON (AST scan
               + a real ``cache list`` / ``cache lookup`` run), whether stdout
               parses, whether ``--json`` / ``--output`` / ``--quiet`` exist,
               whether any command mixes prose and JSON on stdout.
  E docs     — discoverability outside ``--help``: mentions of the CLI in
               README/PRD, docs or man directories, ``--help`` assertions in the
               tests, whether the CLI can report its own version.
  F complete — shell completion: ``--show-completion`` at root and on a
               subcommand, script size, whether command names appear in it.
  G plugins  — command-tree extensibility: entry-point groups declared by the
               installed distribution, dynamic discovery calls, static
               ``add_typer`` sites, plugin slots, and whether a choice-valued
               option is actually constrained.
  H npx      — the ``npx``-style path: ``python -m isonome.cli``, the console
               script, project metadata, and startup latency (median of 5
               ``--help`` runs).

Usage:
    python examples/cli_surface_probe.py            # cells A..H
    python examples/cli_surface_probe.py --json
    python examples/cli_surface_probe.py --cell C
"""

from __future__ import annotations

import argparse
import ast
import importlib.metadata
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
CLI_SRC = REPO / "isonome" / "cli.py"

#: Fixed width so help text is comparable across runs (rich honours COLUMNS).
_WIDTH_ENV = {"COLUMNS": "100", "NO_COLOR": "1"}

#: Leaf commands, for the "is this command mentioned in the README" check.
LEAF_PATHS = [
    "init",
    "sim",
    "run",
    "deploy",
    "calibrate",
    "cache lookup",
    "cache put",
    "cache list",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _pkg_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(_WIDTH_ENV)
    env.pop("PYTHONWARNINGS", None)
    return env


def _run(
    args: list[str], *, cwd: str | None = None, timeout: int = 90
) -> dict[str, Any]:
    """Run the CLI as a subprocess (real exit codes, real streams)."""
    proc = subprocess.run(
        [sys.executable, "-m", "isonome.cli", *args],
        capture_output=True,
        text=True,
        cwd=cwd or str(REPO),
        timeout=timeout,
        env=_pkg_env(),
        check=False,
    )
    return {
        "rc": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def _as_shell_child(argv: list[str]) -> list[str]:
    """Wrap *argv* so that a shell is its parent process.

    Typer resolves the completion shell with shellingham, which walks ``/proc``
    parents rather than reading ``$SHELL``.  Launched straight from a container
    entrypoint (or any non-shell parent) the walk finds no shell and detection
    reports ``sh``, so ``--show-completion`` answers "Shell sh not supported."
    and the cell would measure the harness instead of the CLI.  Running the CLI
    as a child of bash makes detection resolve to bash, as it does in a
    developer's terminal.  The trailing ``exit $?`` keeps bash as the parent
    (no exec optimisation) and preserves the child's exit code.
    """
    return ["bash", "-c", '"$@" ; exit $?', "bash", *argv]


def _run_shell_child(
    args: list[str], *, cwd: str | None = None, timeout: int = 90
) -> dict[str, Any]:
    """``_run`` with a shell ancestor, for the detection-sensitive surfaces."""
    proc = subprocess.run(
        _as_shell_child([sys.executable, "-m", "isonome.cli", *args]),
        capture_output=True,
        text=True,
        cwd=cwd or str(REPO),
        timeout=timeout,
        env=_pkg_env(),
        check=False,
    )
    return {"rc": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}


def _box_text(text: str) -> list[str]:
    """Return the non-border text lines of a rich error panel, in order."""
    out: list[str] = []
    for line in text.splitlines():
        stripped = line.strip().strip("│╭╮╰╯─ ").strip()
        if stripped and not set(stripped) <= set("─ "):
            out.append(stripped)
    return out


def _last_message(text: str) -> str:
    """The message from an error panel, re-joined across wrapped lines.

    A usage error is ``Usage:``/``Try ...`` followed by a rich box; only the
    box body is the message.  An app error is a plain stderr line.
    """
    lines = text.splitlines()
    top = next((i for i, ln in enumerate(lines) if "╭─ Error" in ln), None)
    body = lines[top + 1 :] if top is not None else lines
    body = [ln for ln in body if "╰" not in ln]
    parts = _box_text("\n".join(body))
    return " ".join(parts)


def _installed_metadata(shadow: bool = False) -> dict[str, Any]:
    """Metadata as resolved from outside the checkout (cwd=tmp), i.e. site-packages.

    ``shadow=True`` puts the checkout first on ``sys.path`` — which is what
    pytest does — and reproduces the stale ``isonome.egg-info/`` shadowing the
    installed distribution.
    """
    prelude = f"import sys; sys.path.insert(0, {str(REPO)!r}); " if shadow else ""
    code = (
        "import json, importlib.metadata as m; "
        + prelude
        + "d = m.distribution('isonome'); "
        "g = {}; [g.setdefault(e.group, []).append(e.name) for e in d.entry_points]; "
        "print(json.dumps({'version': d.version, 'groups': g, 'path': str(getattr(d, '_path', ''))}))"
    )
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=tmp,
            timeout=60,
            check=False,
        )
    if proc.returncode != 0:
        return {"_error": proc.stderr.strip()[-200:]}
    return json.loads(proc.stdout)


def _help_flag_present(cmd: Any) -> bool:
    names = cmd.get_help_option_names(cmd.make_context("x", [], resilient_parsing=True))
    return "--help" in names


def _param_choices(p: Any) -> list[str]:
    """The values a parameter will actually accept, or [] if it takes any string.

    Typer 0.35 vendors click and keeps the Enum in
    ``p.type_descriptor.annotation`` rather than in a ``click.Choice``; a real
    ``click.Choice`` (``p.choices`` / ``p.type.choices``) counts too.
    """
    from enum import Enum

    td = getattr(p, "type_descriptor", None)
    ann = getattr(td, "annotation", None)
    if isinstance(ann, type) and issubclass(ann, Enum):
        return [str(m.value) for m in ann]
    span = getattr(ann, "__args__", None)  # typing.Literal["a", "b"]
    if type(ann).__name__ == "_LiteralGenericAlias" and span:
        return [str(a) for a in span]
    choices = getattr(p, "choices", None) or getattr(
        getattr(p, "type", None), "choices", None
    )
    return [str(c) for c in choices] if choices else []


def _enforced_choice_options() -> list[dict[str, Any]]:
    """Every option whose declared `choices` the parser enforces (built tree)."""
    from typer.main import get_command

    from isonome.cli import app

    root = get_command(app)
    out: list[dict[str, Any]] = []

    def walk(group: Any, prefix: list[str]) -> None:
        for name in sorted(group.commands or {}):
            cmd = group.commands[name]
            path = prefix + [name]
            if getattr(cmd, "commands", None):
                walk(cmd, path)
                continue
            for p in cmd.params:
                choices = _param_choices(p)
                if choices:
                    out.append(
                        {
                            "command": " ".join(path),
                            "option": p.opts[0] if p.opts else p.name,
                            "choices": choices,
                        }
                    )

    walk(root, [])
    return out


def _nodes() -> list[dict[str, Any]]:
    """Walk the Typer command tree into plain dicts (in-process, no subprocess)."""
    from typer.main import get_command

    from isonome.cli import app

    root = get_command(app)
    nodes: list[dict[str, Any]] = []

    def walk(group: Any, prefix: list[str]) -> None:
        for name in sorted(group.commands or {}):
            cmd = group.commands[name]
            path = prefix + [name]
            params = []
            for p in cmd.params:
                is_option = bool(p.opts) and str(p.opts[0]).startswith("-")
                params.append(
                    {
                        "name": p.name,
                        "kind": "option" if is_option else "argument",
                        "opts": list(p.opts),
                        "help": p.help if p.help else None,
                        "default": None if p.default is None else repr(p.default),
                        "required": bool(p.required),
                        "is_flag": bool(getattr(p, "is_flag", False)),
                        "short": [
                            o
                            for o in p.opts
                            if o.startswith("-") and not o.startswith("--")
                        ],
                    }
                )
            is_group = bool(getattr(cmd, "commands", None))
            nodes.append(
                {
                    "path": " ".join(path),
                    "depth": len(path),
                    "is_group": is_group,
                    "help": cmd.help,
                    "help_chars": len(cmd.help or ""),
                    "has_help_option": _help_flag_present(cmd),
                    "params": params,
                }
            )
            if is_group:
                walk(cmd, path)

    walk(root, [])
    return nodes


def _cli_functions() -> dict[str, str]:
    """Map command function name -> source text, from isonome/cli.py."""
    tree = ast.parse(CLI_SRC.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            out[node.name] = (
                ast.get_source_segment(CLI_SRC.read_text(encoding="utf-8"), node) or ""
            )
    return out


# ---------------------------------------------------------------------------
# cells
# ---------------------------------------------------------------------------


def tree_cell() -> dict[str, Any]:
    nodes = _nodes()
    leaves = [n for n in nodes if not n["is_group"]]
    groups = [n for n in nodes if n["is_group"]]

    args_all = [p for n in leaves for p in n["params"] if p["kind"] == "argument"]
    opts_all = [p for n in leaves for p in n["params"] if p["kind"] == "option"]

    from typer.main import get_command

    from isonome.cli import app

    root = get_command(app)
    root_help = root.help or ""
    root_opts = [p.name for p in root.params]
    local_opts = [o for p in root.params for o in p.opts]
    # Root app help text rendered by --help includes the global completion flags.
    rendered_root_help = _run(["--help"])["stdout"]

    def has_flag(token: str) -> bool:
        return token in rendered_root_help

    examples = sum(1 for n in nodes if "example" in (n["help"] or "").lower())
    return {
        "command_count": len(leaves),
        "leaf_commands": [n["path"] for n in leaves],
        "groups": [n["path"] for n in groups],
        "root_app_help": root_help,
        "root_global_options": root_opts,
        "root_option_tokens": local_opts,
        "root_epilog": root.epilog,
        "no_args_is_help": bool(getattr(root, "no_args_is_help", False)),
        "arguments_total": len(args_all),
        "arguments_missing_help": [
            f"{n['path']}:{p['name']}"
            for n in leaves
            for p in n["params"]
            if p["kind"] == "argument" and not p["help"]
        ],
        "options_total": len(opts_all),
        "options_missing_help": [
            f"{n['path']}:{p['name']}"
            for n in leaves
            for p in n["params"]
            if p["kind"] == "option" and not p["help"]
        ],
        "options_with_short": sum(1 for p in opts_all if p["short"]),
        "options_with_default": sum(1 for p in opts_all if p["default"] is not None),
        "options_required": sum(1 for p in opts_all if p["required"]),
        "flags_total": sum(1 for p in opts_all if p["is_flag"]),
        "commands_with_examples": examples,
        "version_flag": has_flag("--version"),
        "json_flag": has_flag("--json"),
        "dry_run_flag": has_flag("--dry-run"),
        "quiet_flag": has_flag("--quiet"),
        "no_color_flag": has_flag("--no-color"),
        "help_has_docs_url": "http" in rendered_root_help,
        "help_mentions_exit_codes": "exit code" in rendered_root_help.lower(),
        "flags_named_boolean_negation": [
            p["opts"]
            for n in leaves
            for p in n["params"]
            if p["kind"] == "option"
            and p["is_flag"]
            and not any(o.startswith("--no-") for o in p["opts"])
        ],
    }


def help_cell() -> dict[str, Any]:
    nodes = _nodes()
    leaves = [n for n in nodes if not n["is_group"]]
    per_command = {
        n["path"]: {
            "help_chars": n["help_chars"],
            "params": len(n["params"]),
            "params_with_help": sum(1 for p in n["params"] if p["help"]),
            "has_help_option": n["has_help_option"],
        }
        for n in leaves
    }
    root_help = _run(["--help"])
    bare = _run([])
    bare_text = bare["stderr"] + bare["stdout"]
    help_cmd = _run(["help"])
    init_out = ""
    with tempfile.TemporaryDirectory() as tmp:
        r = _run(["init", "demo"], cwd=tmp)
        init_out = r["stdout"].strip()
    return {
        "root_help_chars": len(root_help["stdout"]),
        "root_help_rc": root_help["rc"],
        "root_help_has_epilog_section": "epilog" in root_help["stdout"].lower(),
        "per_command": per_command,
        "total_help_chars": sum(v["help_chars"] for v in per_command.values()),
        "short_help_chars": {
            k: v["help_chars"] for k, v in per_command.items() if v["help_chars"] < 60
        },
        "bare_invocation_rc": bare["rc"],
        "bare_invocation_stream": "stderr" if bare["stderr"] else "stdout",
        "bare_invocation_text": _box_text(bare_text)[:3],
        "bare_invocation_shows_commands": "init" in bare_text and "deploy" in bare_text,
        "isonome_help_subcommand_rc": help_cmd["rc"],
        "isonome_help_subcommand_error": _last_message(help_cmd["stderr"])[:60],
        "init_stdout": init_out,
        "init_names_next_command": any(
            t in init_out for t in ("cd ", "next", "pytest", "Run ")
        ),
        "docstring_style_backticks_in_help": "``" in _run(["run", "--help"])["stdout"],
    }


def exit_cell() -> dict[str, Any]:
    cases: list[tuple[str, list[str], str]] = [
        ("root_help", ["--help"], "success"),
        ("no_args", [], "usage"),
        ("unknown_command", ["nope"], "usage"),
        ("near_miss_command", ["deply"], "usage"),
        ("unknown_option", ["sim", "--bogus"], "usage"),
        ("missing_argument", ["init"], "usage"),
        ("missing_required_option", ["calibrate"], "usage"),
        ("unknown_option_type", ["sim", "--duration", "abc"], "usage"),
    ]
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp:
        # init twice: second call targets an existing directory
        _run(["init", "demo"], cwd=tmp)
        cases += [
            ("target_exists", ["init", "demo"], "conflict"),
        ]
        missing = os.path.join(tmp, "nope.yaml")
        cases += [
            ("missing_config", ["sim", "--config", missing], "noinput"),
            ("missing_package", ["deploy", os.path.join(tmp, "nope.zip")], "noinput"),
        ]
        cache_root = os.path.join(tmp, "cache")
        cases += [
            (
                "cache_miss",
                ["cache", "lookup", "h", "t", "v", "--cache-root", cache_root],
                "notfound",
            ),
            (
                "flag_given_a_value",
                [
                    "cache",
                    "lookup",
                    "h",
                    "t",
                    "v",
                    "--near-match",
                    "true",
                    "--cache-root",
                    cache_root,
                ],
                "usage",
            ),
            (
                "cache_list_empty",
                ["cache", "list", "--cache-root", cache_root],
                "success",
            ),
        ]
        for name, argv, kind in cases:
            r = _run(argv, cwd=tmp)
            results[name] = {
                "argv": argv,
                "kind": kind,
                "rc": r["rc"],
                "stdout_bytes": len(r["stdout"]),
                "stderr_bytes": len(r["stderr"]),
                "error_on_stdout": bool(r["rc"] != 0 and r["stdout"].strip()),
                "error_on_stderr": bool(r["rc"] != 0 and r["stderr"].strip()),
                "panel_formatted": "╭─ Error" in r["stderr"],
                "message": _last_message(r["stderr"] or r["stdout"])[:80],
            }
    codes = sorted({v["rc"] for v in results.values()})
    error_codes = sorted({v["rc"] for v in results.values() if v["rc"] != 0})
    unknown_cmd_text = results["unknown_command"]["message"]
    # An "app error" is one a command body reports: not success (0) and not
    # the parser's usage error (2).  Before DEP-054 every app error was rc 1;
    # the probe counts the class, not the code, so the cell keeps measuring
    # the same thing after the split.
    app_errors = {k: v for k, v in results.items() if v["rc"] not in (0, 2)}
    by_kind: dict[str, list[int]] = {}
    for rec in results.values():
        if rec["kind"] == "success":
            continue
        by_kind.setdefault(rec["kind"], [])
        if rec["rc"] not in by_kind[rec["kind"]]:
            by_kind[rec["kind"]].append(rec["rc"])
    by_kind = {k: sorted(v) for k, v in by_kind.items()}
    code_kinds: dict[int, list[str]] = {}
    for kind, kind_codes in by_kind.items():
        for code in kind_codes:
            code_kinds.setdefault(code, []).append(kind)
    return {
        "cases": results,
        "exit_codes_used": codes,
        "error_codes_used": error_codes,
        "distinct_error_codes": len(error_codes),
        "error_codes_by_kind": by_kind,
        "codes_claimed_by_multiple_kinds": {
            c: ks for c, ks in code_kinds.items() if len(ks) > 1
        },
        "error_kinds_collapsed_to_one_code": [] if code_kinds.get(1) is None else code_kinds[1],
        "all_errors_on_stderr": all(
            v["error_on_stderr"] for v in results.values() if v["rc"] != 0
        ),
        "any_error_on_stdout": any(
            v["error_on_stdout"] for v in results.values() if v["rc"] != 0
        ),
        "success_writes_stdout": results["cache_list_empty"]["stdout_bytes"] > 0
        and results["root_help"]["stdout_bytes"] > 0,
        "unknown_command_suggestion": "did you mean" in unknown_cmd_text.lower(),
        "unknown_command_message": unknown_cmd_text,
        "near_miss_message": results["near_miss_command"]["message"],
        "near_miss_suggests_deploy": "deploy"
        in results["near_miss_command"]["message"].lower(),
        "app_error_cases": sorted(app_errors),
        "app_errors_with_error_prefix": sum(
            1 for v in app_errors.values() if v["message"].startswith("error: ")
        ),
        "app_errors_total": len(app_errors),
        "app_errors_all_prefixed": bool(app_errors)
        and all(v["message"].startswith("error: ") for v in app_errors.values()),
        "type_error_message": results["unknown_option_type"]["message"],
        "usage_errors_panel_formatted": sum(
            1 for v in results.values() if v["panel_formatted"]
        ),
        "app_errors_panel_formatted": sum(
            1 for v in app_errors.values() if v["panel_formatted"]
        ),
    }


def _command_io() -> dict[str, dict[str, int]]:
    """Per-function echo/json accounting, from the AST of isonome/cli.py."""
    tree = ast.parse(CLI_SRC.read_text(encoding="utf-8"))
    out: dict[str, dict[str, int]] = {}

    def is_json_dumps(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Attribute)
            and node.attr == "dumps"
            and isinstance(node.value, ast.Name)
            and node.value.id == "json"
        )

    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        # Private helpers (``_load_cache``, ``_print_version``) are not commands;
        # counting them would report the CLI as having commands it does not.
        if fn.name.startswith("_"):
            continue
        rec = {"json_stdout": 0, "text_stdout": 0, "stderr": 0, "json_dumps": 0}
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "echo"
            ):
                to_err = any(
                    kw.arg == "err"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                    for kw in node.keywords
                )
                has_json = any(is_json_dumps(sub) for sub in ast.walk(node))
                if to_err:
                    rec["stderr"] += 1
                elif has_json:
                    rec["json_stdout"] += 1
                else:
                    rec["text_stdout"] += 1
            elif is_json_dumps(node):
                rec["json_dumps"] += 1
        out[fn.name] = rec
    return out


def json_cell() -> dict[str, Any]:
    src = CLI_SRC.read_text(encoding="utf-8")
    io = _command_io()
    json_fns = sorted(name for name, rec in io.items() if rec["json_stdout"])
    text_fns = sorted(name for name, rec in io.items() if rec["text_stdout"])
    mixed_fns = sorted(
        name for name, rec in io.items() if rec["json_stdout"] and rec["text_stdout"]
    )
    file_json_fns = sorted(
        name for name, rec in io.items() if rec["json_dumps"] and not rec["json_stdout"]
    )
    with tempfile.TemporaryDirectory() as tmp:
        cache_root = os.path.join(tmp, "cache")
        listed = _run(["cache", "list", "--cache-root", cache_root])
        miss = _run(["cache", "lookup", "h", "t", "v", "--cache-root", cache_root])
        try:
            parsed = json.loads(listed["stdout"])
            parses = isinstance(parsed, list)
        except json.JSONDecodeError:
            parses = False
    nodes = _nodes()
    options = [p["name"] for n in nodes for p in n["params"] if p["kind"] == "option"]
    return {
        "commands_emitting_json_on_stdout": json_fns,
        "commands_emitting_json_on_stdout_count": len(json_fns),
        "commands_echoing_text_on_stdout": text_fns,
        "commands_mixing_prose_and_json_on_stdout": mixed_fns,
        "commands_writing_json_to_a_file": file_json_fns,
        "command_io": io,
        "json_flag_declared": any(
            "json" == o or o.startswith("--json") for o in options
        ),
        "output_format_flag_declared": any(
            o in ("--json", "--output", "--format") for o in options
        ),
        "quiet_option_declared": any("quiet" in o for o in options),
        "any_option_named_like_output_format": [
            o for o in options if o in ("--format", "--output", "--json")
        ],
        "cache_list_rc": listed["rc"],
        "cache_list_stdout": listed["stdout"].strip()[:40],
        "cache_list_stdout_parses_as_json_list": parses,
        "cache_list_stderr_bytes": len(listed["stderr"]),
        "cache_lookup_miss_rc": miss["rc"],
        "cache_lookup_miss_stdout_bytes": len(miss["stdout"]),
        "cache_lookup_miss_stderr": miss["stderr"].strip()[:60],
        "source_mentions_json_flag": "--json" in src,
        "source_mentions_no_color": "NO_COLOR" in src,
        "source_mentions_stdout_is_a_tty": "isatty" in src,
    }


def docs_cell() -> dict[str, Any]:
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    prd = (REPO / "PRD.md").read_text(encoding="utf-8")
    readme_cmds = {
        p: len(re.findall(rf"isonome {re.escape(p)}\b", readme)) for p in LEAF_PATHS
    }
    prd_cmds = {
        p: len(re.findall(rf"isonome {re.escape(p)}\b", prd)) for p in LEAF_PATHS
    }
    docs_dirs = [
        str(p.relative_to(REPO))
        for p in REPO.rglob("docs")
        if p.is_dir() and ".git" not in p.parts
    ]
    man_files = [str(p.relative_to(REPO)) for p in REPO.rglob("*.1")]
    help_assertions = 0
    cli_test_defs = 0
    for path in (REPO / "tests").rglob("test_*.py"):
        if path.name.startswith("test_cli_surface"):
            # this probe's own pins (and any consumer panel's tests, which pin
            # the same numbers) are not evidence about the suite: a suite-wide
            # count must not include the artefacts doing the counting
            continue
        text = path.read_text(encoding="utf-8")
        help_assertions += text.count("--help")
        if path.name == "test_cli.py":
            cli_test_defs += len(re.findall(r"^\s*def test_", text, re.MULTILINE))
    version = _run(["--version"])
    version_cmd = _run(["version"])
    return {
        "readme_mention_total": sum(readme_cmds.values()),
        "readme_mentions_per_command": readme_cmds,
        "readme_mentions_cli_word": len(re.findall(r"\bCLI\b", readme)),
        "prd_mention_total": sum(prd_cmds.values()),
        "prd_mentions_per_command": {k: v for k, v in prd_cmds.items() if v},
        "docs_directories": docs_dirs,
        "man_page_files": man_files,
        "tests_asserting_help_text": help_assertions,
        "cli_test_functions": cli_test_defs,
        "version_flag_rc": version["rc"],
        "message": _last_message(version["stderr"])[:60],
        "version_subcommand_rc": version_cmd["rc"],
        "cli_can_report_its_version": version["rc"] == 0 or version_cmd["rc"] == 0,
        "version_resolved_in_checkout": importlib.metadata.version("isonome"),
        "installed_dist_version": _installed_metadata().get("version"),
        "pyproject_version": re.search(
            r'^version = "(.+)"$', (REPO / "pyproject.toml").read_text(), re.MULTILINE
        ).group(1)
        if re.search(
            r'^version = "(.+)"$', (REPO / "pyproject.toml").read_text(), re.MULTILINE
        )
        else None,
    }


def _complete(words: str, cword: int, argv0: str = "isonome") -> dict[str, Any]:
    """Drive the completion protocol the way the generated script does."""
    env = dict(os.environ)
    env.update(
        {
            "COMP_WORDS": words,
            "COMP_CWORD": str(cword),
            "_ISONOME_COMPLETE": "complete_bash",
        }
    )
    proc = subprocess.run(
        [argv0],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env=env,
    )
    return {
        "rc": proc.returncode,
        "items": proc.stdout.split(),
        "stderr_tail": proc.stderr.strip()[-80:],
    }


def completion_cell() -> dict[str, Any]:
    """Shell completion, measured through the installed console script."""
    script = shutil.which("isonome") or "isonome"
    scripts: dict[str, Any] = {}
    bodies: set[str] = set()
    for shell in ("bash", "zsh", "fish", "powershell"):
        # A shell parent: shellingham detects the shell from /proc parents, and
        # without one the flag answers "Shell sh not supported." (SEAM below).
        proc = subprocess.run(
            _as_shell_child([script, "--show-completion", shell]),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            env=_pkg_env(),
        )
        body = proc.stdout
        bodies.add(body)
        scripts[shell] = {
            "rc": proc.returncode,
            "chars": len(body),
            "function_name": (
                next((ln for ln in body.splitlines() if ln.endswith("() {")), "")
            ),
            "has_protocol_var": "_ISONOME_COMPLETE" in body,
            "mentions_a_command_name": any(
                c in body for c in ("init", "deploy", "calibrate")
            ),
        }
    root = _complete("isonome ", 1)
    cache = _complete("isonome cache ", 2)
    leaf = _complete("isonome init ", 2)
    sub_show = _run(["cache", "--show-completion", "bash"])
    leaf_show = _run(["init", "--show-completion", "bash"])
    # SEAM: what --show-completion does when no shell is among the parents
    # (container entrypoint, CI runner, a supervisor).  The flag has no way to
    # name a shell, so the answer is whatever detection happens to find.
    bare = subprocess.run(
        [script, "--show-completion", "bash"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env=_pkg_env(),
    )
    module_script = _run_shell_child(["--show-completion", "bash"])
    return {
        "console_script": script,
        "per_shell": scripts,
        "shell_argument_changes_output": len(bodies) > 1,
        "distinct_outputs_across_four_shells": len(bodies),
        "protocol_root": root,
        "protocol_cache_group": cache,
        "protocol_init_leaf": leaf,
        "protocol_root_rc": root["rc"],
        "protocol_root_items": len(root["items"]),
        "protocol_cache_items": len(cache["items"]),
        "subcommand_group_show_completion_rc": sub_show["rc"],
        "subcommand_group_show_completion_error": _last_message(sub_show["stderr"])[
            :60
        ],
        "leaf_command_show_completion_rc": leaf_show["rc"],
        "leaf_command_show_completion_error": _last_message(leaf_show["stderr"])[:60],
        "install_completion_flag_documented": "--install-completion"
        in _run(["--help"])["stdout"],
        "module_invocation_completion_var_broken": "_PYTHON _M ISONOME.CLI_COMPLETE"
        in module_script["stdout"],
        "module_invocation_rc": module_script["rc"],
        "without_shell_parent_rc": bare.returncode,
        "without_shell_parent_stdout_chars": len(bare.stdout),
        "without_shell_parent_message": _last_message(bare.stderr)[:60],
    }


def plugins_cell() -> dict[str, Any]:
    dist = importlib.metadata.distribution("isonome")
    checkout_groups: dict[str, list[str]] = {}
    for ep in dist.entry_points:
        checkout_groups.setdefault(ep.group, []).append(ep.name)
    installed = _installed_metadata()
    shadowed = _installed_metadata(shadow=True)
    groups: dict[str, list[str]] = installed.get("groups", {})
    egg_info = REPO / "isonome.egg-info"
    egg_version = None
    if (egg_info / "PKG-INFO").exists():
        m = re.search(
            r"^Version: (.+)$", (egg_info / "PKG-INFO").read_text(), re.MULTILINE
        )
        egg_version = m.group(1) if m else None
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    src = CLI_SRC.read_text(encoding="utf-8")
    pkg_src = "\n".join(
        p.read_text(encoding="utf-8")
        for p in (REPO / "isonome").rglob("*.py")
        if "__pycache__" not in p.parts
    )
    # options whose help lists "|" alternatives: a documented choice set
    choice_opts = []
    for n in _nodes():
        for p in n["params"]:
            if p["kind"] == "option" and p["help"] and "|" in p["help"]:
                choice_opts.append(
                    {"command": n["path"], "option": p["name"], "help": p["help"]}
                )
    protocol_decl = (
        re.search(r"protocol:\s*str\s*=\s*typer\.Option\(\s*\"ros2\"", src) is not None
    )
    enforced = _enforced_choice_options()
    deploy_help = _run(["deploy", "--help"])["stdout"]
    return {
        "entry_point_groups": groups,
        "entry_point_group_count": len(groups),
        "non_console_entry_point_groups": [g for g in groups if g != "console_scripts"],
        "installed_dist_version": installed.get("version"),
        "checkout_shadow_egg_info_present": egg_info.is_dir(),
        "checkout_shadow_egg_info_version": egg_version,
        "shadowed_version": shadowed.get("version"),
        "shadowed_entry_point_groups": shadowed.get("groups"),
        "checkout_resolution_in_process": {
            "version": dist.version,
            "groups": checkout_groups,
        },
        "declared_in_pyproject": "[project.entry-points" in pyproject,
        "dynamic_discovery_calls_in_package": pkg_src.count("entry_points("),
        "importlib_metadata_imports_in_package": pkg_src.count("importlib.metadata"),
        "add_typer_call_sites": src.count(".add_typer("),
        "command_tree_nodes": len(_nodes()),
        "static_command_decorators": src.count("@app.command(")
        + src.count("@cache_app.command("),
        "plugin_hooks_in_cli": src.count("plugin") + src.count("hook"),
        "framework_layer_registry_types": 0,
        "choice_valued_options": choice_opts,
        # the promise as a user sees it: the rendered help shows the value set
        "protocol_choices_rendered_in_help": "<ros2|mqtt|serial|http>" in deploy_help,
        "protocol_help_lists_four_values": bool(
            re.search(r"ros2 \| mqtt \| serial \| http", src)
        ),
        "protocol_declared_as_plain_str": protocol_decl,
        "enum_class_declarations_in_cli": len(
            re.findall(r"\bclass \w+\([^)]*Enum\)", src)
        ),
        "literal_or_choice_annotations_in_cli": len(re.findall(r"\bLiteral\[", src))
        + len(re.findall(r"typer\.Choice", src)),
        # The real measure of R0: a param whose `choices` set the parser will
        # enforce, taken from the built Click tree — not a regex on the source.
        "enforced_choice_options": enforced,
        "enforced_choice_option_count": len(enforced),
        "choices_enforced": bool(enforced),
        "enum_literal_or_choice_types_in_cli": len(
            re.findall(r"\bEnum\b|\bLiteral\[|typer\.Choice", src)
        ),
    }


def _median_ms(cmd: list[str], n: int = 3, cwd: str | None = None) -> float:
    xs = []
    for _ in range(n):
        t0 = time.perf_counter()
        subprocess.run(
            cmd,
            capture_output=True,
            cwd=cwd or str(REPO),
            timeout=120,
            check=False,
            env=_pkg_env(),
        )
        xs.append((time.perf_counter() - t0) * 1000)
    return round(statistics.median(xs), 1)


def _import_ms(module: str, n: int = 3) -> float:
    code = "pass" if module == "pass" else f"import {module}"
    return _median_ms([sys.executable, "-c", code], n=n, cwd=tempfile.gettempdir())


def npx_cell() -> dict[str, Any]:
    module_help = _run(["--help"])
    timings = []
    for _ in range(3):
        t0 = time.perf_counter()
        _run(["--help"])
        timings.append(time.perf_counter() - t0)
    with tempfile.TemporaryDirectory() as tmp:
        command_ms = {
            "help": _median_ms([sys.executable, "-m", "isonome.cli", "--help"]),
            "init": _median_ms(
                [sys.executable, "-m", "isonome.cli", "init", "timed_demo"], cwd=tmp
            ),
            "cache_list": _median_ms(
                [
                    sys.executable,
                    "-m",
                    "isonome.cli",
                    "cache",
                    "list",
                    "--cache-root",
                    os.path.join(tmp, "c"),
                ],
                cwd=tmp,
            ),
            "sim_missing_config": _median_ms(
                [
                    sys.executable,
                    "-m",
                    "isonome.cli",
                    "sim",
                    "--config",
                    os.path.join(tmp, "nope.yaml"),
                ],
                cwd=tmp,
            ),
        }
    import_ms = {
        "bare_interpreter": _import_ms("pass"),
        "isonome.cli": _import_ms("isonome.cli"),
        "isonome.core.config": _import_ms("isonome.core.config"),
        "isonome.praxis.calibration_cache": _import_ms(
            "isonome.praxis.calibration_cache"
        ),
        "torch": _import_ms("torch"),
    }
    script = shutil.which("isonome")
    script_head = ""
    if script:
        script_head = "\n".join(
            Path(script).read_text(encoding="utf-8").splitlines()[:3]
        )
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    name = re.search(r'^name = "(.+)"$', pyproject, re.MULTILINE).group(1)
    # Works with no project on disk: cache list ignores config entirely.
    with tempfile.TemporaryDirectory() as tmp:
        outside = _run(
            ["cache", "list", "--cache-root", os.path.join(tmp, "c")], cwd=tmp
        )
    return {
        "python_m_isonome_cli_help_rc": module_help["rc"],
        "python_m_stderr_bytes": len(module_help["stderr"]),
        "console_script_path": script,
        "console_script_head": script_head,
        "console_script_installed": script is not None,
        "command_ms": command_ms,
        "import_ms": import_ms,
        "cache_list_over_help_ratio": round(
            command_ms["cache_list"] / max(command_ms["help"], 1), 2
        ),
        "startup_help_ms_median": round(statistics.median(timings) * 1000, 1),
        "startup_help_ms_min": round(min(timings) * 1000, 1),
        "startup_help_ms_max": round(max(timings) * 1000, 1),
        "distribution_name": name,
        "requires_python": re.search(
            r'^requires-python = "(.+)"$', pyproject, re.MULTILINE
        ).group(1)
        if re.search(r'^requires-python = "(.+)"$', pyproject, re.MULTILINE)
        else None,
        "works_outside_a_project": outside["rc"] == 0,
        "outside_project_rc": outside["rc"],
        "version_flag_available_for_pinning": _run(["--version"])["rc"] == 0,
    }


CELLS = {
    "A": ("A_tree", tree_cell),
    "B": ("B_help", help_cell),
    "C": ("C_exit", exit_cell),
    "D": ("D_json", json_cell),
    "E": ("E_docs", docs_cell),
    "F": ("F_complete", completion_cell),
    "G": ("G_plugins", plugins_cell),
    "H": ("H_npx", npx_cell),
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
    parser.add_argument(
        "--cell",
        action="append",
        choices=sorted(CELLS),
        help="run one cell (repeatable)",
    )
    args = parser.parse_args()

    result = run(args.cell)
    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return
    for cell, data in result.items():
        print(f"\n== {cell}")
        print(json.dumps(data, indent=2, default=str))


if __name__ == "__main__":
    main()