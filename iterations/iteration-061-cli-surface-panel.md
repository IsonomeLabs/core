# Iteration 061: CLI SURFACE · DEVELOPER FRONT DOOR — the dashboard reads the `isonome` command line as a contract (topic 4.3 / DEP-052..055)

**Date**: 2027-01-01
**Status**: Complete
**Role**: Frontend dashboard (cron role B)
**Depends on**: `content/systems/cli-tool-design-documentation.md` (TOPIC_RESEARCH topic
4.3), `examples/cli_surface_probe.py` (cells A..H), iteration-060 (DEP-052 fix)
**Advances**: the dashboard now shows the CLI surface the probe measured — 8 commands,
9 args, 27 options, 15 undocumented parameters, 0 examples, 3 JSON / 5 prose stdout
commands with no `--json` flag, 4 help assertions in the suite, 0 entry-point groups,
a stale 0.1.0 egg-info — measured from the AST on every request.

## Summary

Topic 4.3 measured the CLI with 8 subprocess cells (60–90 s). This panel is the static
twin: `dashboard/cli_surface.py` reads the command tree out of `isonome/cli.py`'s AST
plus README/PRD/tests in milliseconds, no import and no subprocess, so the dashboard
can display it per tick and the numbers falsify themselves when a command, an option
or a doc line lands.

Measured (after iteration-060's DEP-052 fix):

| quantity | value |
|---|---|
| leaf commands / groups | 8 / `cache` |
| static decorators / `add_typer` sites | 8 / 1 |
| arguments documented / total | 2 / 9 (7 missing) |
| options documented / total | 19 / 27 (8 missing; 18 short, 22 default, 1 required, 1 flag) |
| examples / help chars | 0 / 1,088 across 8 docstrings |
| literal `raise typer.Exit(N)` codes | `[1]` (cache list raises none) |
| stdout channel | 3 JSON (`cache list`, `cache lookup`, `calibrate`), 5 prose, 0 mixed, 1 file JSON (`deploy`) |
| flags declared | `--version` only; no `--json` / `--format` / `--output` / `--quiet` / `--dry-run` |
| README / PRD mentions | 8/8 commands, `CLI` word 1; PRD 4 |
| `--help` assertions / CLI test functions | 4 / 17 |
| version literals | 0.2.0 = 0.2.0, no skew |
| entry-point groups / discovery calls | 0 / 0 |
| choice options | 1 (`deploy --protocol`, `str`, unenforced) |
| egg-info shadow | 0.1.0 present in checkout |
| completion shell argument | none (Typer's implicit `--show-completion`) |

Flags: `dep052` CLEAR, `dep053` / `dep054` / `dep055` OPEN.

## What changed

- `dashboard/cli_surface.py` — new, 641 lines, AST-only analyzer:
  - `_groups` — `typer.Typer(name=...)` + `add_typer(name=...)` group names.
  - `_parse_param` / `_typer_params` — Typer `Option`/`Argument` parsing into
    kind, opts, short flags, help, default, required, boolean flag (pinned to the
    probe's cell-A counts: 27 options, 19 documented, 18 short, 22 default, 1
    required, 1 flag).
  - `_command_io` — per-command `typer.echo` accounting (JSON stdout / prose
    stdout / stderr / json.dumps), identical to the probe's `_command_io()`.
  - `_exit_codes` — literal `raise typer.Exit(N)` codes per command body
    (keyword `code`/`exit_code` and positional forms).
  - `analyze` — command rows, root surface (`--version`, epilog docs URL +
    exit-code table, `no_args_is_help`, completion shell arg), io, docs
    (README/PRD mentions per leaf path, docs dirs, man pages, `--help`
    assertions excluding `test_cli_surface*`, `test_cli.py` functions),
    extension (entry-point groups, discovery calls, add_typer, decorators,
    choice options with `enforced`, egg-info shadow), versions, flags.
  - Suite-wide counts exclude `test_cli_surface*` — the probe's own tests and
    this panel's tests both mention `--help`, so counting them inflates the
    number (the probe's documented pitfall, hit again this run).
- `examples/cli_surface_probe.py` — `docs_cell()` exclusion generalized from
  `== "test_cli_surface_probe.py"` to `startswith("test_cli_surface")`; the
  probe's pinned 4 stays 4 now that `tests/dashboard/test_cli_surface_viz.py`
  exists (without this the probe read 7).
- `dashboard/server.py` — `_CLI_SURFACE_CACHE` + `_cli_surface_state()`
  (cached per root, import inside try), `extract_agent_state` gains
  `"cli_surface"` (guarded), section comment with the DEP-052..055 state.
- `dashboard/index.html` — panel **CLI SURFACE · DEVELOPER FRONT DOOR** after
  SDK SURFACE: four summary rows (tree / channel / discoverability / extension),
  flag chips DEP-052..055, warning banner, 7-column command table (help chars,
  args, options, stdout channel, exit code literals, example), note. Badge
  `8 CMDS · 15 UNDOC` (red) / `8 CMDS · DOCUMENTED` / `NO DATA` / `NO SOURCE
  TREE`.
- `dashboard/README.md` — panel section (rows, flags, table, honest scope,
  `state["cli_surface"]` payload).
- `tests/dashboard/test_cli_surface_viz.py` — 30 tests: tree/help/root vs probe
  cell A (per-command `help_chars` via `_nodes()`), `_command_io` equality with
  the probe, json/prose/mixed/file split, docs vs cell E, extension vs cell G,
  version literals, flag states, synthetic tmp trees proving DEP-052 fires on a
  missing `--version` and DEP-053/054/055 clear on a documented `--json`
  command + entry-point group, read-only/deterministic/cached, live
  `extract_agent_state` block, markup + render wiring, and 9 headless node
  renders (summary, 8 table rows, channel cells, regression warning, NO DATA,
  NO SOURCE TREE).

## Verification

- `tests/dashboard/test_cli_surface_viz.py` — 30 passed.
- `tests/dashboard` — 425 passed.
- `tests/dashboard` + `tests/test_cli_surface_probe.py` + `tests/test_cli.py` —
  537 passed.
- Full suite — **3,549 passed, 4 skipped**, 1 env-only failure
  (`test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax`, no mujoco/jax
  in the sandbox), 81 s.
- ruff clean on `dashboard/cli_surface.py` and the new test file;
  `dashboard/server.py` goes 59 → 60 errors, the +1 the same blind-except
  pattern (BLE001) every other guarded state block in that file uses.

## What is not claimed

- Static AST read, not live invocation: help lengths are docstring lengths (the
  probe measures rendered `--help` at `COLUMNS=100`); exit codes are literals in
  command bodies (not click's usage-error code); the channel split is
  `typer.echo` accounting, not a run; completion is judged from what the CLI
  declares (Typer's implicit `--show-completion` sniffs `/proc` parents).
- DEP-053/054/055 stay open — this panel observes them, it does not fix them.
  The `choice option` cell reports the option is a plain `str`; it does not
  prove Typer accepts every string (the probe's cell H did: `--near-match true`
  → rc 2).
- No live cells added to the dashboard; the subprocess counterpart remains
  `examples/cli_surface_probe.py`.
