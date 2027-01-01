# Iteration 057: a URDF is required for the body, not for the Agent — named error + a scaffold that writes one (DEP-045)

**Date**: 2027-01-01
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: research topic 3.1 (`content/robotics/open-source-agentic-sdk.md` §2.4–§2.5, R3/R4), DEP-045
**Advances**: `isonome init demo && cd demo && python -m pytest tests -q` exits **0** (was 1),
and `Agent(AppConfig())` constructs in an empty directory (was `IsADirectoryError`).

## Summary

DEP-045 had two halves, both on the same first command a stranger runs:

1. **Zero-config could not construct.** `SomaConfig.urdf_path` defaulted to `""`, and
   `SomaLayer` did `Path(urdf_path)` → `Path("") == Path(".")` → `ET.parse('.')` →
   `IsADirectoryError`. A missing file raised a bare `FileNotFoundError` from the XML
   parser with no mention of the config key.
2. **The scaffold named a URDF it never wrote.** `isonome init` wrote `config.yaml` with
   `soma.urdf_path: urdf/robot.urdf` and no `urdf/` directory; the scaffold's own
   `tests/test_agent.py` (`Agent(AppConfig())`) then failed on the line above.

## What changed

- `SomaConfig.urdf_path: str | None = None` — `None` means "no body declared".
- `isonome/core/layers/soma.py`:
  - `MissingURDFError(FileNotFoundError)` — message names `soma.urdf_path` and, when a
    path was given, the path. Raised by `_require_urdf()` for `None`, `""`, whitespace,
    a directory, and a non-existent file; `NaiveMapper` uses it.
  - `SomaLayer(urdf_path=None)` constructs with `naive_mapper=None` and
    `_morphology_analyzer=None`; new `has_urdf` property. `on_boot` logs
    `soma_layer_booting` with `joints: None` and warns `soma_bridge_without_urdf` when a
    bridge is attached without a URDF (instead of the joint-count mismatch check).
  - The body-dependent paths call `_require_mapper(...)` / raise `MissingURDFError`
    naming the key: `perceive`, `observe_result`, `morphology`, `topology_vector`,
    `_robot_hash`, `load_kernel` (joint dims), `apply_kernel`.
- `isonome/core/agent.py`: passes `Path(config.soma.urdf_path)` only when set, else `None`.
- `isonome/bridge/factory.py`: checks for a missing `urdf_path` before `Path(...)`.
- `isonome/cli.py`: `INIT_FILES` gains `urdf/robot.urdf` — a minimal three-joint revolute
  arm (base + l1/l2/l3, revolute j1/j2/j3 with limits) matching the `config.yaml` the
  scaffold already wrote. The scaffold's own test is unchanged.

## Measurements

`python examples/sdk_surface_probe.py --cell D`:

| quantity | before | after |
|---|---|---|
| `files_created` | 11 | **12** (`urdf/robot.urdf`) |
| `config_urdf_target_exists` | False | **True** |
| `scaffold_test_exit_code` | 1 | **0** (`1 passed`) |
| `zero_config_agent_constructs` | False (`IsADirectoryError`) | **True** |
| `default_config_urdf_path_repr` | `'' -> Path('') == '.'` | `None (SomaConfig.urdf_path default)` |

`--cell C`: `agent_from_readme_error` `FileNotFoundError` → **`MissingURDFError`**
(`Agent(config)` with `soma.urdf_path: my_robot.urdf` still fails, now naming the key).

`--cell A`: `public_classes` 233 → **234**, `docstring_coverage` 0.8697 → **0.8702**
(`MissingURDFError`, with a docstring, in `core/layers/soma.py`).

Dashboard SDK SURFACE panel (`dashboard/sdk_surface.py::analyze`):
`flags.dep045` True → **False** (`soma_urdf_default: null`, `urdf_dir_created: true`,
`file_count: 11`); the panel renders a null default as `unset (None)`.

## Exit question answered: yes

- `isonome init demo && cd demo && python -m pytest tests -q` → **0** (`1 passed`).
- `Agent(AppConfig())` in an empty directory → constructs (`has_urdf is False`); boots and
  shuts down; the first body path raises `MissingURDFError` naming `soma.urdf_path`.
- The scaffold's `config.yaml` resolves: `AppConfig.from_yaml` gives
  `urdf/robot.urdf`, the file exists, 3 actuated joints, `NaiveMapper` agrees, and
  `Agent(config)` constructs with its own body.

## Tests

`tests/test_urdf_required.py` (new, 15 tests) — the error class and messages; zero-config
construct/boot/body-path errors; empty-string-is-unset and a real URDF still mapping;
the scaffold writes a parsable URDF, its agent constructs with its own config, its
pytest exits 0, and zero-config constructs in an empty directory (subprocess).

`tests/test_sdk_surface_probe.py` — cell A/C/D pins rewritten to the measured post-fix
state (`test_scaffold_test_passes_out_of_the_box`, `test_zero_config_agent_constructs`,
`test_config_references_a_urdf_the_scaffold_writes`, `test_init_creates_twelve_files`).

`tests/dashboard/test_sdk_surface_viz.py` — namespace 234 / 0.8702, LIVE flags now two
clear (044, 045) and two active (046, 047), warnings name two defects, `urdf` cell
`unset (None)`, scaffold `11`, scaffold flags test rewritten.

`tests/test_core.py` — `SomaConfig().urdf_path is None`.

Full suite: **3315 passed, 4 skipped, 1 failed** — the single failure is the known
env-only `tests/test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax` (no
mujoco/jax in this sandbox).

## Boundary of this change

DEP-046 (`layers_dir` is still read by nothing; 0 entry-point groups) and DEP-047 (version
0.2.0 vs 0.1.0, no stability doc, no CI) stay open. The scaffold's `config.yaml` still
selects `bridge.engine: pybullet`, so running the scaffold's `main.py` needs
`isonome[sim]`; only construction/boot via the config is covered here. `NaiveMapper`
still maps a real URDF as before (no change to the mapping math).

## Files

- `isonome/core/config.py`
- `isonome/core/layers/soma.py`
- `isonome/core/agent.py`
- `isonome/bridge/factory.py`
- `isonome/cli.py`
- `examples/sdk_surface_probe.py`
- `dashboard/sdk_surface.py`, `dashboard/index.html`
- `tests/test_urdf_required.py` (new)
- `tests/test_sdk_surface_probe.py`, `tests/test_core.py`, `tests/dashboard/test_sdk_surface_viz.py`
