# Iteration 056: the declared install imports everything — numpy declared, torch loaded lazily (DEP-044)

**Date**: 2027-01-01
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: research topic 3.1 (`content/robotics/open-source-agentic-sdk.md` §2.3, §2.9 R1),
DEP-044
**Advances**: `pydantic`, `typer`, `rich`, `numpy` + the package's own modules — **13 of 13**
public modules import (was 3/13). `import torch` appears on no module-level path of the 13;
`torch` stays a `vla` extra. A torch-less install can `import isonome.core.agent` and only
fails when an `Agent` is constructed, with `MissingOptionalDependency` naming
`isonome[vla]` instead of a bare `ModuleNotFoundError` at import.

## Summary

The declared install could not import the package. Blocking every third-party name not in
`[project].dependencies` in a fresh interpreter, 3 of 13 public modules imported; 10 raised
`ModuleNotFoundError`. Two walls, both structural:

1. **numpy was never declared.** `isonome/types/__init__.py:28` imports it at module scope
   and every pillar imports `isonome.types`, so 6 modules fell at one line. numpy has no
   optional question — it moved to `[project].dependencies` (`numpy>=1.24`).
2. **torch was imported at module scope in 6 places** while being declared only under the
   `vla` extra. Declaring it as a base dependency would pull the whole VLA stack into
   every install, so the imports were made lazy instead:
   - `isonome/utils/optional_deps.py` (new): `torch()` / `pybullet()` import on first use,
     cache the module, and raise `MissingOptionalDependency(ImportError)` whose message
     names the extra (`pip install 'isonome[vla]'`).
   - `utils/morphology.py`, `praxis/calibration_cache.py`,
     `core/unified_calibration_cache.py`, `core/ports/body_bridge.py`: the torch import
     moves into the function that uses it (`_compute_hash`, `_build_topology_vector`,
     `find_near_matches`, `_tensor_to_list`, `_canonical_to_robot_dof`,
     `_camera_frames_to_tensors`); annotations survive via `TYPE_CHECKING`.
   - `core/state.py`: pydantic resolves field annotations at class creation, so
     `torch.Tensor` in a field annotation is a runtime dependency even with
     `arbitrary_types_allowed`. Fields now annotate `TensorLike` — `torch.Tensor` under
     `TYPE_CHECKING`, `Any` at runtime. Every validator on those fields is `mode="before"`
     and still coerces with `torch.as_tensor`, so the accepted input and the stored value
     are unchanged.
   - `core/agent.py`: the torch-backed layer stack (`Soma/JEPA/Cortex/Reflex/Plasticity`)
     is imported by `Agent.__init__` through `_import_layers()`. `import
     isonome.core.agent` no longer imports torch; constructing the agent does, and the
     error names the extra.

## Measurements

`python examples/sdk_surface_probe.py --cell B` (read-only, 5 subprocesses):

| quantity | before | after |
|---|---|---|
| `importable_with_declared_deps_count` | 3 / 13 | **13 / 13** |
| `failed_with_declared_deps_count` | 10 | **0** |
| `fails_when_only_torch_blocked` | 6 (`bridge, cognition, core.agent, core.app, praxis, safety`) | **[]** |
| `fails_when_only_numpy_blocked` | 6 (`types, agent, equilibrium, cognition, mneme, praxis`) | **6, unchanged** (numpy is a real dependency, now declared) |
| `importable_if_numpy_declared_count` | 7 | **13** |
| `declared_dependency_names` | pydantic, rich, typer | **numpy, pydantic, rich, typer** |
| wheel `Requires-Dist` | no numpy | **`numpy>=1.24`**; `torch; extra == 'vla'` unchanged |
| wheel `file_count` | 110 | **111** (`utils/optional_deps.py`) |

`python examples/sdk_surface_probe.py --cell A`: python_files 106 → 107,
public_classes 232 → 233, public_functions 26 → 28, docstring_coverage 0.8682 → 0.8697.

## Exit question answered: yes

In a process where every undeclared third-party name is blocked, `from isonome.agent import
IsonomeAgent` and all 12 other public modules import. With torch alone blocked, an
`Agent(AppConfig())` raises `MissingOptionalDependency` whose message contains
`isonome[vla]`; `optional_deps.torch()` raises the same class. `_import_layers()` is the
only new call in `Agent.__init__`; the layer constructors are unchanged.

## Tests

`tests/test_import_closure.py` — 9 tests: numpy declared, torch only in the `vla` extra +
not in base deps, no declared name appears in the blocked list, all 13 import with every
undeclared name blocked, all 13 import with torch blocked, helper + `Agent(AppConfig())`
name the extra (subprocess), helper caches the module, and two tensor-path round trips
(`TopologyVector` hash, `UnifiedCalibrationCache.find_near_matches`) still work with torch
installed.

`tests/test_sdk_surface_probe.py` pins updated to the measured post-fix state:
`test_declared_dependencies_are_three` → `_are_four`,
`test_three_of_thirteen_public_modules_import` → `test_all_thirteen_public_modules_import`,
`test_torch_is_required_by_the_runtime_not_only_the_vla_extra` →
`test_torch_is_no_longer_required_at_import`,
`test_declaring_numpy_alone_leaves_six_modules_needing_torch` →
`test_declaring_numpy_closes_the_import_closure`, plus cell A/H counts.

Full suite: **3269 passed, 4 skipped, 1 failed** — the single failure is the known
env-only `tests/test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax` (no mujoco/jax
in this sandbox).

## Boundary of this change

`core/layers/*` still import torch at module scope — they *are* torch code — and are now
only reached through `_import_layers()`. `[project.entry-points]`, `layers_dir` (DEP-046)
and the scaffold's urdf (DEP-045) are untouched. `pyproject` version is still 0.2.0 vs
`__version__` 0.1.0 (DEP-047).

## Files

- `isonome/utils/optional_deps.py` (new)
- `isonome/utils/morphology.py`
- `isonome/praxis/calibration_cache.py`
- `isonome/core/unified_calibration_cache.py`
- `isonome/core/ports/body_bridge.py`
- `isonome/core/state.py`
- `isonome/core/agent.py`
- `pyproject.toml`
- `tests/test_import_closure.py` (new)
- `tests/test_sdk_surface_probe.py`
