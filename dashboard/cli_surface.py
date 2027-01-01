"""Static CLI-surface analysis for the dashboard's CLI SURFACE panel.

Research topic 4.3 measured the developer surface of the ``isonome`` command
line: the command tree, how much of it is documented in ``--help``, whether
stdout is a machine channel, what the exit codes promise, whether completion
and plugins exist, and whether the CLI is mentioned anywhere a user reads.
The subprocess probe ``examples/cli_surface_probe.py`` answers those with real
invocations (8 cells, ~60–90 s).  This module measures the same surface from
the source tree alone — AST of ``isonome/cli.py`` plus the README, PRD and
tests — so the dashboard can show it on every request for milliseconds and the
panel can falsify itself when a command, an option or a doc line lands.

Measured statically (no subprocess, no import of ``isonome``):

  * command tree — every top-level function decorated with
    ``@<app>.command(...)``, its group (from ``typer.Typer(name=...)`` /
    ``add_typer(name=...)``), docstring help length, arguments and options,
    which have help text, defaults, short flags, boolean flags, examples.
  * root surface — ``--version`` on the root callback, the epilog text
    (docs URL, exit-code table), and whether ``--json`` / ``--dry-run`` /
    ``--quiet`` / ``--no-color`` are declared anywhere.
  * machine channel — per-command ``typer.echo`` accounting, split into JSON
    on stdout / prose on stdout / stderr, so a command that mixes the two is
    visible (probe cell D does this from the server side too).
  * discoverability — per-command mentions in README/PRD, docs directories,
    man pages, ``--help`` assertions in the suite (excluding the probe's own
    pins), CLI test functions, version agreement between pyproject and
    ``isonome.__version__``.
  * extension — entry-point groups declared in pyproject, dynamic discovery
    calls in the package, ``add_typer`` sites, option help that lists a
    ``a | b | c`` choice set while the option is a plain ``str``.
  * completion — whether the CLI declares a shell argument for completion
    (Typer's implicit ``--show-completion`` sniffs the parent process instead).

Defect flags (True = defect present, matching the dashboard's other panels):

  DEP-052  RESOLVED (iteration-060): the root has an eager ``--version``
           callback and ``isonome.__version__`` agrees with pyproject.  The flag
           fires again if the flag disappears or the two literals skew.
  DEP-053  no ``--json``/``--format``/``--output`` flag; 3 of 8 commands emit
           JSON on stdout by accident and 5 emit prose, with no declared split.
  DEP-054  ``--help`` is not a reference: undocumented args/options, 0
           examples, and a choice set written in a help string while the
           option is a plain ``str`` (nothing validates it).
  DEP-055  no plugin/entry-point extension surface, and a stale
           ``isonome.egg-info`` in the checkout shadows the installed dist.
"""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path
from typing import Any

#: Mirrors ``examples/cli_surface_probe.py::LEAF_PATHS``; a test pins the two
#: lists together so the panel and the probe cannot drift apart.
LEAF_PATHS: tuple[str, ...] = (
    "init",
    "sim",
    "run",
    "deploy",
    "calibrate",
    "cache lookup",
    "cache put",
    "cache list",
)


# ---------------------------------------------------------------------------
# AST helpers
# ---------------------------------------------------------------------------


def _docstring(node: ast.FunctionDef) -> str:
    return ast.get_docstring(node, clean=True) or ""


def _is_typer_call(expr: ast.AST, kinds: tuple[str, ...]) -> bool:
    return (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr in kinds
        and isinstance(expr.func.value, ast.Name)
        and expr.func.value.id == "typer"
    )


def _const_str(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _is_ellipsis(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is Ellipsis


def _decorator_call(dec: ast.AST, attr: str) -> tuple[ast.Call | None, str | None]:
    """Return (call, typer-variable-name) for ``@<var>.<attr>(...)``."""
    target = dec
    if isinstance(dec, ast.Call):
        target = dec.func
    if (
        isinstance(target, ast.Attribute)
        and target.attr == attr
        and isinstance(target.value, ast.Name)
    ):
        return (dec if isinstance(dec, ast.Call) else ast.Call(
            func=target, args=[], keywords=[]), target.value.id)
    return (None, None)


def _keyword(call: ast.Call, name: str) -> ast.AST | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _parse_param(arg: ast.arg, default: ast.AST | None) -> dict[str, Any]:
    """Classify one ``typer`` parameter the way the probe walks ``cmd.params``."""
    annotation = ast.unparse(arg.annotation) if arg.annotation is not None else None
    rec: dict[str, Any] = {
        "name": arg.arg,
        "annotation": annotation,
        "kind": "argument",
        "opts": [],
        "short": [],
        "help": None,
        "default": None,
        "required": default is None,
        "is_flag": False,
    }
    if default is None:
        # bare parameter: Typer makes it a required positional argument
        rec["kind"] = "argument"
        rec["required"] = True
        return rec
    if _is_typer_call(default, ("Option", "Argument")):
        call = default  # type: ignore[assignment]
        kind = "option" if call.func.attr == "Option" else "argument"  # type: ignore[union-attr]
        args = list(call.args)
        positional_default = args[0] if args else None
        tokens = [s for s in (_const_str(a) for a in args[1:]) if s]
        help_node = _keyword(call, "help")
        rec["kind"] = kind
        rec["opts"] = tokens
        rec["short"] = [t for t in tokens if t.startswith("-") and not t.startswith("--")]
        rec["help"] = _const_str(help_node) if help_node is not None else None
        rec["required"] = bool(
            (positional_default is not None and _is_ellipsis(positional_default))
            or _is_ellipsis(_keyword(call, "default") or ast.Constant(None))
        )
        if (
            rec["required"]
            or positional_default is None
            or (isinstance(positional_default, ast.Constant)
                and positional_default.value is None)
        ):
            rec["default"] = None
        else:
            rec["default"] = ast.unparse(positional_default)
        if kind == "option":
            rec["is_flag"] = bool(
                annotation in ("bool", "Optional[bool]")
                and isinstance(positional_default, ast.Constant)
                and isinstance(positional_default.value, bool)
            )
    else:
        # plain default: Typer treats a parameter with a default as an option
        rec["kind"] = "option"
        rec["default"] = None if (
            isinstance(default, ast.Constant) and default.value is None
        ) else ast.unparse(default)
        is_bool_default = (
            isinstance(default, ast.Constant) and isinstance(default.value, bool)
        )
        rec["is_flag"] = bool(is_bool_default and annotation in ("bool", "Optional[bool]"))
    return rec


def _typer_params(node: ast.FunctionDef) -> list[dict[str, Any]]:
    args = list(node.args.args)
    defaults: list[ast.AST | None] = [None] * (len(args) - len(node.args.defaults))
    defaults += list(node.args.defaults)
    return [
        _parse_param(a, d)
        for a, d in zip(args, defaults)
        if a.arg not in ("self", "cls")
    ]


def _groups(tree: ast.Module, cli_src: str) -> dict[str, str]:
    """Map a Typer variable name → group name it is mounted under."""
    var_names: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and _is_typer_call(node.value, ("Typer",)):
            call = node.value  # type: ignore[assignment]
            name_node = _keyword(call, "name")
            gname = _const_str(name_node) if name_node is not None else None
            for target in node.targets:
                if isinstance(target, ast.Name):
                    var_names[target.id] = gname or target.id
    # ``app.add_typer(cache_app, name="cache")`` names the mounted group
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_typer"
            and node.args
            and isinstance(node.args[0], ast.Name)
        ):
            kw = _keyword(node, "name")
            if kw is not None and _const_str(kw):
                var_names[node.args[0].id] = _const_str(kw) or node.args[0].id
    return var_names


def _command_io(tree: ast.Module) -> dict[str, dict[str, int]]:
    """Per-command ``typer.echo`` accounting, from the AST (probe cell D)."""

    def is_json_dumps(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Attribute)
            and node.attr == "dumps"
            and isinstance(node.value, ast.Name)
            and node.value.id == "json"
        )

    out: dict[str, dict[str, int]] = {}
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        # Private helpers are not commands; counting them reports commands
        # the CLI does not have (the probe hit this with _print_version).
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


def _enum_members(src: str, annotation: str, enum_classes: set[str]) -> list[str]:
    """Member values of an Enum class declared in cli.py, or Literal args."""
    if annotation.startswith("Literal["):
        return [a.strip().strip('\'"') for a in annotation[8:-1].split(",")]
    if annotation in enum_classes:
        try:
            tree = ast.parse(src)
        except SyntaxError:
            return []
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == annotation:
                return [
                    stmt.value.value
                    for stmt in node.body
                    if isinstance(stmt, ast.Assign)
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)
                ]
    return []


def _int_constants(tree: ast.Module) -> dict[str, int]:
    """Module-level ``NAME = <int>`` constants (the EXIT_* table)."""
    out: dict[str, int] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, int)
        ):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = node.value.value
    return out


def _resolve_int(node: ast.AST | None, consts: dict[str, int]) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.Name):
        return consts.get(node.id)
    return None


def _exit_codes(fn: ast.FunctionDef, consts: dict[str, int] | None = None) -> list[int]:
    """Every exit code a command body can return.

    Two shapes, both resolved through the module's EXIT_* table since
    iteration-062: ``raise typer.Exit(N)`` (literal or constant) and the
    uniform ``_fail(message, CODE)`` helper that prints ``error: …``.
    """
    consts = consts or {}
    codes: set[int] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Raise) and node.exc is not None:
            exc = node.exc
            if (
                isinstance(exc, ast.Call)
                and isinstance(exc.func, ast.Attribute)
                and exc.func.attr == "Exit"
            ):
                arg = exc.args[0] if exc.args else None
                if arg is None:
                    for kw in exc.keywords:
                        if kw.arg in ("code", "exit_code"):
                            arg = kw.value
                code = _resolve_int(arg, consts)
                if code is not None:
                    codes.add(code)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_fail"
        ):
            arg = node.args[1] if len(node.args) > 1 else None
            code = _resolve_int(arg, consts)
            if code is not None:
                codes.add(code)
    return sorted(codes)


def _stderr_echo_sites(tree: ast.Module) -> dict[str, int]:
    """How many command-body failures bypass ``_fail``.

    ``_fail`` itself echoes ``error: <message>`` to stderr; every other
    ``typer.echo(..., err=True)`` is a second error shape, so the count is the
    defect measure for DEP-054's "one error format" rule.
    """

    def is_stderr_echo(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "echo"
            and any(
                kw.arg == "err" and isinstance(kw.value, ast.Constant) and kw.value.value
                for kw in node.keywords
            )
        )

    total = sum(1 for n in ast.walk(tree) if is_stderr_echo(n))
    helper = next(
        (
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_fail"
        ),
        None,
    )
    in_helper = sum(1 for n in ast.walk(helper) if is_stderr_echo(n)) if helper else 0
    return {"stderr_echoes_total": total, "fail_helper_echoes": in_helper, "raw_stderr_echoes": total - in_helper}


def _module_constants(tree: ast.Module) -> list[str]:
    """Every module-level string constant (epilog, help text, scaffolds)."""
    strings: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for sub in ast.walk(node.value):
                s = _const_str(sub)
                if s:
                    strings.append(s)
    return strings


# ---------------------------------------------------------------------------
# Source-tree measurements
# ---------------------------------------------------------------------------


def _readme_mentions(path: Path, leaf_paths: list[str]) -> dict[str, int]:
    if not path.exists():
        return {p: 0 for p in leaf_paths}
    text = path.read_text(encoding="utf-8")
    return {
        p: len(re.findall(rf"isonome {re.escape(p)}\b", text)) for p in leaf_paths
    }


def _version_literals(root: Path, pkg: Path) -> dict[str, Any]:
    pyproject_version = None
    pyproject = root / "pyproject.toml"
    if pyproject.exists():
        try:
            cfg = tomllib.loads(pyproject.read_text())
            pyproject_version = cfg.get("project", {}).get("version")
        except tomllib.TOMLDecodeError:
            pyproject_version = None
    package_version = None
    init = pkg / "__init__.py"
    if init.exists():
        try:
            tree = ast.parse(init.read_text(encoding="utf-8"))
            for node in tree.body:
                if (
                    isinstance(node, ast.Assign)
                    and any(
                        isinstance(t, ast.Name) and t.id == "__version__"
                        for t in node.targets
                    )
                    and _const_str(node.value) is not None
                ):
                    package_version = _const_str(node.value)
        except SyntaxError:
            package_version = None
    return {
        "pyproject_version": pyproject_version,
        "package_version": package_version,
        "version_skew": bool(
            pyproject_version is not None
            and package_version is not None
            and pyproject_version != package_version
        ),
    }


def analyze(root: Path | str) -> dict[str, Any]:
    """Measure the CLI surface from ``root``'s source tree (AST only)."""
    root = Path(root)
    pkg = root / "isonome"
    cli_path = pkg / "cli.py"
    if not cli_path.exists():
        return {"available": False, "root": str(root)}

    src = cli_path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return {"available": False, "root": str(root), "error": "cli.py syntax error"}

    group_vars = _groups(tree, src)
    consts = _int_constants(tree)
    stderr_sites = _stderr_echo_sites(tree)
    root_var = "app"
    commands: list[dict[str, Any]] = []
    root_params: list[dict[str, Any]] = []
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        params = _typer_params(fn)
        decorated = False
        for dec in fn.decorator_list:
            call, var = _decorator_call(dec, "callback")
            if call is not None and var == root_var:
                root_params = params
                decorated = True
                break
            call, var = _decorator_call(dec, "command")
            if call is None or var is None:
                continue
            # explicit command name is the first positional string, else the
            # function name with underscores turned into hyphens (Typer)
            explicit = next((s for s in (_const_str(a) for a in call.args) if s), None)
            cmd_name = explicit or fn.name.replace("_", "-")
            if var in group_vars and var != root_var:
                path = f"{group_vars[var]} {cmd_name}"
            else:
                path = cmd_name
            commands.append({
                "path": path,
                "function": fn.name,
                "group": group_vars.get(var) if var != root_var else None,
                "help": _docstring(fn),
                "help_chars": len(_docstring(fn)),
                "params": params,
                "exit_codes": _exit_codes(fn, consts),
            })
            decorated = True
            break
        if not decorated and fn.name.startswith("_"):
            continue

    commands.sort(key=lambda c: c["path"])
    leaf_paths = [c["path"] for c in commands]

    io = _command_io(tree)
    for cmd in commands:
        cmd["io"] = io.get(cmd["function"], {
            "json_stdout": 0, "text_stdout": 0, "stderr": 0, "json_dumps": 0,
        })
        cmd["args_total"] = sum(1 for p in cmd["params"] if p["kind"] == "argument")
        cmd["args_documented"] = sum(
            1 for p in cmd["params"] if p["kind"] == "argument" and p["help"]
        )
        cmd["options_total"] = sum(1 for p in cmd["params"] if p["kind"] == "option")
        cmd["options_documented"] = sum(
            1 for p in cmd["params"] if p["kind"] == "option" and p["help"]
        )

    args_all = [p for c in commands for p in c["params"] if p["kind"] == "argument"]
    opts_all = [p for c in commands for p in c["params"] if p["kind"] == "option"]
    arg_missing = [
        f"{c['path']}:{p['name']}"
        for c in commands
        for p in c["params"]
        if p["kind"] == "argument" and not p["help"]
    ]
    opt_missing = [
        f"{c['path']}:{p['name']}"
        for c in commands
        for p in c["params"]
        if p["kind"] == "option" and not p["help"]
    ]

    json_fns = sorted(name for name, rec in io.items() if rec["json_stdout"])
    text_fns = sorted(name for name, rec in io.items() if rec["text_stdout"])
    mixed_fns = sorted(
        name for name, rec in io.items() if rec["json_stdout"] and rec["text_stdout"]
    )
    file_json_fns = sorted(
        name for name, rec in io.items() if rec["json_dumps"] and not rec["json_stdout"]
    )

    all_opt_tokens = [t for p in opts_all for t in p["opts"]]
    root_tokens = [t for p in root_params for t in p["opts"]]
    consts = _module_constants(tree)
    const_blob = "\n".join(consts)

    readme = root / "README.md"
    prd = root / "PRD.md"
    leaf_list = leaf_paths or list(LEAF_PATHS)
    readme_cmds = _readme_mentions(readme, leaf_list)
    prd_cmds = _readme_mentions(prd, leaf_list)
    readme_text = readme.read_text(encoding="utf-8") if readme.exists() else ""

    docs_dirs = sorted(
        str(p.relative_to(root))
        for p in root.rglob("docs")
        if p.is_dir() and ".git" not in p.parts and "__pycache__" not in p.parts
    )
    man_pages = sorted(
        str(p.relative_to(root))
        for p in root.rglob("*.1")
        if ".git" not in p.parts
    )

    help_assertions = 0
    cli_test_defs = 0
    tests_dir = root / "tests"
    if tests_dir.is_dir():
        for path in tests_dir.rglob("test_*.py"):
            # The probe's own pins and this panel's own tests are not evidence
            # about the suite: counting them makes the number grow as the probe
            # lands (documented pitfall — a suite-wide count includes its own
            # test file).
            if path.name.startswith("test_cli_surface"):
                continue
            text = path.read_text(encoding="utf-8")
            help_assertions += text.count("--help")
            if path.name == "test_cli.py":
                cli_test_defs += len(re.findall(r"^\s*def test_", text, re.MULTILINE))

    versions = _version_literals(root, pkg)

    pyproject = root / "pyproject.toml"
    entry_groups: list[str] = []
    console_scripts: list[str] = []
    if pyproject.exists():
        try:
            cfg = tomllib.loads(pyproject.read_text())
            proj = cfg.get("project", {})
            entry_groups = sorted((proj.get("entry-points") or {}).keys())
            console_scripts = sorted((proj.get("scripts") or {}).keys())
        except tomllib.TOMLDecodeError:
            pass

    egg_info = root / "isonome.egg-info"
    egg_version = None
    if (egg_info / "PKG-INFO").exists():
        m = re.search(
            r"^Version: (.+)$", (egg_info / "PKG-INFO").read_text(), re.MULTILINE
        )
        egg_version = m.group(1) if m else None

    # options whose help lists "a | b | c" alternatives: a documented choice
    # set that nothing validates while the annotation is a plain str
    choice_opts = [
        {
            "command": c["path"],
            "option": p["name"],
            "tokens": p["opts"],
            "annotation": p["annotation"],
            "help": p["help"],
            "enforced": bool(
                p["annotation"]
                and re.search(r"\bEnum\b|\bLiteral\[|typer\.Choice", p["annotation"])
            ),
        }
        for c in commands
        for p in c["params"]
        if p["kind"] == "option" and p["help"] and "|" in p["help"]
    ]

    # options whose type is a closed set the parser enforces (DEP-054): an
    # Enum class declared in cli.py, a Literal[...] annotation or a Choice
    enum_classes = set(re.findall(r"\bclass (\w+)\([^)]*Enum\)", src))
    enforced_choice_opts = [
        {
            "command": c["path"],
            "option": p["name"],
            "tokens": p["opts"],
            "annotation": p["annotation"],
            "choices": _enum_members(src, p["annotation"], enum_classes),
        }
        for c in commands
        for p in c["params"]
        if p["kind"] == "option"
        and p["annotation"]
        and (
            p["annotation"] in enum_classes
            or p["annotation"].startswith("Literal[")
            or "Choice" in p["annotation"]
        )
    ]

    flags = {
        # DEP-052 resolved in iteration-060; fires on regression
        "dep052": bool("--version" not in root_tokens or versions["version_skew"]),
        # DEP-053: no declared machine channel, JSON by accident, prose the rest
        "dep053": bool(
            not any(t in ("--json", "--format", "--output") for t in all_opt_tokens)
            or mixed_fns
            or not json_fns
        ),
        # DEP-054: help is not a contract.  Resolved in iteration-062 for its
        # four scope items (protocol choice set, split exit codes, one error
        # shape, negated boolean flag); fires on regression of any of them.
        # The still-open "7 of 9 args undocumented / 0 examples" is DEP-056.
        "dep054": bool(
            any(not c["enforced"] for c in choice_opts)
            or not enforced_choice_opts
            or stderr_sites["raw_stderr_echoes"] > 0
            or len({code for c in commands for code in c["exit_codes"]}) < 3
        ),
        # DEP-055: no extension surface, stale checkout metadata shadows the dist
        "dep055": bool(
            not entry_groups
            or (egg_info.is_dir() and bool(egg_version)
                and egg_version != versions["pyproject_version"])
        ),
    }

    return {
        "available": True,
        "root": str(root),
        "measured_by": "ast",
        "cli_source": str(cli_path.relative_to(root)),
        "cli_lines": len(src.splitlines()),
        "command_count": len(commands),
        "leaf_commands": leaf_paths,
        "groups": sorted({c["group"] for c in commands if c["group"]}),
        "commands": commands,
        "arguments_total": len(args_all),
        "arguments_documented": sum(1 for p in args_all if p["help"]),
        "arguments_missing_help": arg_missing,
        "options_total": len(opts_all),
        "options_documented": sum(1 for p in opts_all if p["help"]),
        "options_missing_help": opt_missing,
        "options_with_short": sum(1 for p in opts_all if p["short"]),
        "options_with_default": sum(
            1 for p in opts_all if p["default"] is not None and not p["required"]
        ),
        "options_required": sum(1 for p in opts_all if p["required"]),
        "flags_total": sum(1 for p in opts_all if p["is_flag"]),
        "commands_with_examples": sum(
            1 for c in commands if "example" in c["help"].lower()
        ),
        "commands_with_docstring": sum(1 for c in commands if c["help"]),
        "help_chars_total": sum(c["help_chars"] for c in commands),
        "exit_code_literals": sorted(
            {code for c in commands for code in c["exit_codes"]}
        ),
        "root_surface": {
            "options": root_params,
            "option_tokens": root_tokens,
            "version_flag": "--version" in root_tokens,
            "install_completion_implicit": "--install-completion" not in src,
            "show_completion_implicit": "--show-completion" not in src,
            "completion_shell_argument": any(
                p["name"] == "shell" for p in root_params
            ),
            "help_has_docs_url": bool(re.search(r"https?://", const_blob)),
            "help_mentions_exit_codes": "exit code" in const_blob.lower(),
            "json_flag": any(t == "--json" for t in all_opt_tokens),
            "dry_run_flag": any(t == "--dry-run" for t in all_opt_tokens),
            "quiet_flag": any(t == "--quiet" for t in all_opt_tokens),
            "no_color_flag": any(t == "--no-color" for t in all_opt_tokens),
            "no_args_is_help": "no_args_is_help" in src,
        },
        "io": {
            "command_io": io,
            "commands_emitting_json_on_stdout": json_fns,
            "commands_emitting_json_on_stdout_count": len(json_fns),
            "commands_echoing_text_on_stdout": text_fns,
            "commands_echoing_text_on_stdout_count": len(text_fns),
            "commands_mixing_prose_and_json_on_stdout": mixed_fns,
            "commands_writing_json_to_a_file": file_json_fns,
        },
        "docs": {
            "readme_mentions_per_command": readme_cmds,
            "readme_mention_total": sum(readme_cmds.values()),
            "readme_mentions_cli_word": len(re.findall(r"\bCLI\b", readme_text)),
            "prd_mentions_per_command": prd_cmds,
            "prd_mention_total": sum(prd_cmds.values()),
            "docs_directories": docs_dirs,
            "man_page_files": man_pages,
            "tests_asserting_help_text": help_assertions,
            "cli_test_functions": cli_test_defs,
        },
        "extension": {
            "entry_point_groups": entry_groups,
            "console_scripts": console_scripts,
            "declared_in_pyproject": "[project.entry-points" in (
                pyproject.read_text() if pyproject.exists() else ""
            ),
            "dynamic_discovery_calls_in_package": sum(
                p.read_text(encoding="utf-8").count("entry_points(")
                for p in pkg.rglob("*.py")
                if "__pycache__" not in p.parts
            ),
            "add_typer_call_sites": src.count(".add_typer("),
            "static_command_decorators": src.count("@app.command(")
            + src.count("@cache_app.command("),
            "choice_valued_options": choice_opts,
            "enforced_choice_options": enforced_choice_opts,
            "enforced_choice_option_count": len(enforced_choice_opts),
            "enum_literal_or_choice_types_in_cli": len(
                re.findall(r"\bEnum\b|\bLiteral\[|typer\.Choice", src)
            ),
            "choices_enforced": bool(enforced_choice_opts),
            "error_sites": stderr_sites,
            "checkout_shadow_egg_info_present": egg_info.is_dir(),
            "checkout_shadow_egg_info_version": egg_version,
        },
        "versions": versions,
        "flags": flags,
    }