# Iteration 062: the exit code is the contract — `--protocol` becomes a closed set and the four failure kinds get four codes (DEP-054)

**Date**: 2027-01-01
**Status**: Complete
**Role**: Improvement (cron role A; run resumed after the previous run was interrupted mid-edit)
**Depends on**: `content/systems/cli-tool-design-documentation.md` (topic 4.3, DEP-054),
`examples/cli_surface_probe.py` (cells C, G), iteration-060 (epilog + `--version`),
iteration-061 (CLI surface panel, which reads the same facts from the AST)
**Advances**: closes DEP-054. `isonome deploy pkg.zip --protocol bogus` is now a usage error
naming the four transports instead of a manifest claiming `"protocol": "bogus"`; a caller
can tell "input missing", "not found", "already exists" and "usage" apart by exit status
alone; every command-body failure is one line, `error: <message>`, on stderr.

## Summary

Topic 4.3 measured two gaps in the same cell: the help string was not a contract.
`deploy --protocol` documented `ros2 | mqtt | serial | http` on a plain `str` and enforced
none of them; and **5 failure kinds shared exit code 1** (conflict, no input ×2, not
found, and the generic "command failed"), with two error formats (8 rich panels for usage
errors, 4 plain lines for app errors) and only **1 of 4** app errors prefixed `Error:`.

Measured after this change (probe cells C + G, 12-invocation matrix):

| quantity | before | after |
|---|---|---|
| exit codes used | `[0, 2, 1]` | `[0, 2, 3, 4, 5]` |
| distinct error codes | 2 | **4** (`2` usage, `3` no input, `4` not found, `5` conflict) |
| kinds collapsed onto one code | 4 (`conflict`, `noinput` ×2, `notfound`) | **0** |
| app errors with the `error:` prefix | 1 / 4 | **4 / 4** |
| app errors rendered as a panel | 0 | 0 (usage stays boxed, 8) |
| error formats | 2 | 2 by design: usage = boxed (Click), app = one line |
| choice options enforced by the parser | 0 | **1** (`deploy --protocol`, `Protocol(str, Enum)`) |
| `--protocol` choices in rendered help | prose in the description | `<ros2\|mqtt\|serial\|http>` |
| stderr echoes bypassing `_fail` | 16 sites | **0** (1 echo total, inside `_fail`) |
| literal exit codes in command bodies | `[1]` | `[1, 3, 4, 5]` |

The exit question DEP-054 posed, answered by running the four invocations:

```
isonome init existing-dir              -> rc 5  error: existing-dir/ already exists
isonome sim --config nope.yaml         -> rc 3  error: Config not found: nope.yaml
isonome cache lookup h t v             -> rc 4  error: No matching cache entry found.
isonome deploy pkg.zip --protocol bogus-> rc 2  boxed panel naming 'ros2', 'mqtt', 'serial', 'http'
```

## What changed

- `isonome/cli.py`:
  - `Protocol(str, Enum)` with `ros2 / mqtt / serial / http`, used as the annotation of
    `deploy --protocol`. Typer renders the set as `<ros2|mqtt|serial|http>` in `--help` and
    the parser rejects anything else at rc 2 — before any manifest is written. A `str, Enum`
    keeps `"ros2" == Protocol.ros2` and JSON-serializes, so the manifest still holds the
    plain string (`protocol.value`).
  - `EXIT_FAILED = 1`, `EXIT_USAGE = 2`, `EXIT_MISSING_INPUT = 3`, `EXIT_NOT_FOUND = 4`,
    `EXIT_ALREADY_EXISTS = 5` as named module constants, and one `_fail(message, code)`
    helper (`typer.echo(f"error: {message}", err=True)` + `typer.Exit(code)`). All 16
    `typer.echo(..., err=True)` sites in command bodies became `_fail(...)` calls (19 call
    sites — some branches share a message); `error_sites.raw_stderr_echoes` is 0.
  - `cache lookup --near-match / --no-near-match` (a boolean flag needs both halves; `--near-match true`
    was rc 2 before).
  - `_EPILOG` now states the full table (0–5) and the one-line error shape; README's
    generated CLI section states the same line (`examples/gen_cli_readme.py`,
    `--check` clean).
  - Mapping chosen: any *missing* file/config/urdf/package → 3; a lookup that matched
    nothing (`cache lookup` miss) → 4; an *existing* target (`init` dir, `deploy` dir) → 5;
    a malformed package or corrupt checkpoint → 1. Usage (Click) stays 2.
- `examples/cli_surface_probe.py` — cells C and G follow the change:
  - cell C computes `error_codes_by_kind` / `codes_claimed_by_multiple_kinds` from the rc
    matrix instead of assuming "collapsed == rc 1", and classifies an "app error" as any
    non-success, non-usage rc (not `rc == 1`), so the cell keeps measuring the property
    after the split; `app_errors_all_prefixed` (4/4) and `error_kinds_collapsed_to_one_code`
    ([]) are new/renamed pins.
  - cell G reads the **built Click tree** for enforced choice sets
    (`_enforced_choice_options`, `_param_choices` handles Typer 0.35's Enum-in-annotation,
    `typing.Literal`, and real `click.Choice`), reports `enforced_choice_options` /
    `enforced_choice_option_count` / `choices_enforced`, `enum_class_declarations_in_cli`
    (1) and `protocol_choices_rendered_in_help` (True, and the old regex
    `choices_enforced` → `protocol_declared_as_plain_str False` flipped).
- `dashboard/cli_surface.py` — the static twin of the same cells: `_enum_members` /
  `_int_constants` / `_resolve_int` / `_exit_codes(fn, consts)` resolve `EXIT_*` names to
  numbers, `_stderr_echo_sites` classifies stderr echoes as `fail_helper` vs `raw`,
  `_module_constants` lists the declared codes, `extension.enforced_choice_options` reads
  `Protocol`'s members from the class body. Flag `dep054` flipped CLEAR.
- `dashboard/index.html` — the CLI surface panel's flagged parameter is now
  `CHOICE OPTIONS: 1 enforced` (vs `0` help-only) and the banner reports the raw echo count
  and the declared exit-code literals instead of "0 enforced".
- `dashboard/README.md` — extension row and flag chips updated for the cleared DEP-054.
- Tests: +7 in `tests/test_cli.py` (`--protocol` closed set, help renders the choices, all
  four values accepted, `--near-match/--no-near-match`, cache miss is rc 4, one error shape,
  `init` existing dir is rc 5 → `exit_code == 5`); `tests/test_calibration_cache.py::test_cli_cache_lookup_missing`
  updated 1 → 4 (caught by the full suite, not by the targeted run — see pitfalls);
  `tests/test_cli_readme.py` exit-code line; `tests/dashboard/test_cli_surface_viz.py` pins
  for enforced choices, exit literals and the CLEAR dep054 flag; probe pins in
  `tests/test_cli_surface_probe.py` (cell C/G).

## Decisions (and what was rejected)

- **Kept the 0–5 numbering, not sysexits' 64–78** (per the DEP's do-not list): this CLI is
  called from shells and `uvx`; 3/4/5 are readable in an `if`.
- **Usage errors stay Click's rc 2 and its boxed panel.** Only command bodies go through
  `_fail`; the parser owns the other eight error cases. `usage_errors_panel_formatted` is 8
  and pinned — the two formats are a boundary, not an accident.
- **`str, Enum` rather than `Literal[...]`**: both are enforced and render the same in
  `--help`; the Enum gives `Protocol` a name the probe and the dashboard can read a member
  list from (a `Literal` has no runtime member list), and keeps `Protocol.ros2 == "ros2"`.
- **No `--force`** (out of scope) and no `--force`-style bypass of the already-exists code 5.
- **`malformed package` → 1, not 3**: the file *was* found; the content is wrong. "Missing
  input" is reserved for lookups that found nothing.

## Verification

- `python -m pytest -q` — full suite `3556 passed, 1 failed` (the failure is the env-only
  `tests/test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax`, no mujoco/jax in the
  sandbox), 4 skipped.
- Probe `--json`: cell C `distinct_error_codes 4`, `codes_claimed_by_multiple_kinds {}`,
  `app_errors_all_prefixed True`, `exit_codes_used [0,2,3,4,5]`; cell G
  `enforced_choice_option_count 1`, `protocol_choices_rendered_in_help True`.
- `python examples/gen_cli_readme.py --check` → rc 0 (README CLI table + exit line match
  the live tree).
- `dashboard.cli_surface.analyze('.')` → `exit_code_literals [1,3,4,5]`,
  `extension.error_sites {stderr_echoes_total 1, fail_helper_echoes 1, raw_stderr_echoes 0}`,
  `flags {'dep052': False, 'dep053': True, 'dep054': False, 'dep055': True}`.
- ruff: no new class of finding on `isonome/cli.py` (one more B008 of the same
  `typer.Option`-in-default kind already present 14×); clean on
  `dashboard/cli_surface.py`, `examples/cli_surface_probe.py`, `examples/gen_cli_readme.py`.

## What is not claimed

- `distinct_error_codes 4` counts the four kinds the probe actually exercises; it does not
  enumerate every `_fail` site. The mapping table above is the source of truth.
- The dashboard reads exit codes from the AST (`EXIT_*` names resolved), not from a run;
  the probe remains the live check.
- DEP-053 (no `--json` / `--quiet` / machine channel on the 5 prose commands) and DEP-055
  (no plugin discovery, stale 0.1.0 egg-info shadow) are still open; this change did not
  touch them.
- The `1` code still exists for "command failed" (malformed package, corrupt checkpoint);
  a caller that wants to treat every non-zero code uniformly can, and the 4 → 1 grouping
  is now documented in the epilog rather than implicit.
