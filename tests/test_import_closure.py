"""Import-closure guard for the declared install (DEP-044).

The 3,259-test suite runs in an environment that already has numpy and torch
installed, so it cannot see that a clean install of `isonome` (declared deps
only) raises ``ModuleNotFoundError`` on the second import in the README.  These
tests run the import in a subprocess with every undeclared third-party name
blocked, so the closure is measured rather than assumed.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# The 13 public modules of the package (mirrors examples/sdk_surface_probe.py).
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

# Third-party top-level names that are NOT base dependencies.  Torch is the
# one that matters: it is a `vla` extra yet the layer stack is written in it.
UNDECLARED_THIRD_PARTY = [
    "torch", "scipy", "transformers", "pybullet", "mujoco", "networkx",
    "websockets", "lerobot",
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


def _run_blocked(blocked: list[str], targets: list[str]) -> dict[str, str]:
    proc = subprocess.run(
        [sys.executable, "-c", _BLOCK_SNIPPET, json.dumps(blocked), json.dumps(targets)],
        capture_output=True, text=True, cwd=str(REPO), timeout=180, check=False,
    )
    assert proc.returncode == 0, proc.stderr[-800:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _pyproject() -> dict:
    return tomllib.loads((REPO / "pyproject.toml").read_text())


def _declared_names() -> set[str]:
    deps = _pyproject()["project"]["dependencies"]
    return {d.split(">=")[0].split("==")[0].split("[")[0].strip() for d in deps}


class TestDeclaredDependencies:
    def test_numpy_is_a_base_dependency(self):
        # isonome/types/__init__.py:28 imports numpy at module scope and every
        # pillar imports isonome.types, so numpy cannot be optional.
        assert "numpy" in _declared_names()

    def test_torch_stays_an_optional_extra(self):
        project = _pyproject()["project"]
        assert "torch" not in _declared_names()
        assert "torch" in project["optional-dependencies"]["vla"]

    def test_no_declared_name_is_blocked_as_undeclared(self):
        assert _declared_names().isdisjoint(UNDECLARED_THIRD_PARTY)


class TestImportClosure:
    def test_all_public_modules_import_with_declared_deps_only(self):
        result = _run_blocked(UNDECLARED_THIRD_PARTY, PUBLIC_MODULES)
        failures = {m: v for m, v in result.items() if v != "ok"}
        assert failures == {}, failures

    def test_torch_blocked_alone_still_leaves_every_module_importable(self):
        # A torch-less install must be importable; only constructing a torch
        # object may fail, and that failure names the extra.
        result = _run_blocked(["torch"], PUBLIC_MODULES)
        failures = {m: v for m, v in result.items() if v != "ok"}
        assert failures == {}, failures


class TestMissingTorchIsNamed:
    _SNIPPET = """
import builtins, json, sys
real = builtins.__import__
def fake(name, *a, **k):
    if name.split(".")[0] == "torch":
        raise ModuleNotFoundError("blocked torch")
    return real(name, *a, **k)
builtins.__import__ = fake
out = {}
from isonome.utils import optional_deps
try:
    optional_deps.torch()
except Exception as e:
    out["helper"] = [type(e).__name__, str(e), isinstance(e, ImportError)]
from isonome.core.agent import Agent
from isonome.core.config import AppConfig
out["agent_import"] = "ok"
try:
    Agent(AppConfig())
except Exception as e:
    out["construct"] = [type(e).__name__, str(e)]
print(json.dumps(out))
"""

    def test_helper_and_agent_construction_name_the_vla_extra(self):
        proc = subprocess.run(
            [sys.executable, "-c", self._SNIPPET],
            capture_output=True, text=True, cwd=str(REPO), timeout=180, check=False,
        )
        assert proc.returncode == 0, proc.stderr[-800:]
        out = json.loads(proc.stdout.strip().splitlines()[-1])

        name, message, is_import_error = out["helper"]
        assert name == "MissingOptionalDependency"
        assert is_import_error is True
        assert "isonome[vla]" in message

        assert out["agent_import"] == "ok"
        cname, cmessage = out["construct"]
        assert cname == "MissingOptionalDependency"
        assert "isonome[vla]" in cmessage

    def test_helper_caches_the_module(self):
        from isonome.utils import optional_deps

        first = optional_deps.torch()
        assert optional_deps.torch() is first
        assert first.__name__ == "torch"


class TestTorchStillWorksWhenInstalled:
    def test_morphology_topology_vector_round_trips(self):
        # The lazy import must not change the tensor path.
        pytest.importorskip("torch")
        from isonome.utils import optional_deps

        torch = optional_deps.torch()
        vec = torch.zeros(32)
        vec[0] = 1.0
        from isonome.utils.morphology import TopologyVector

        tv = TopologyVector(vec)
        assert tv.features.shape == (32,)
        assert len(tv.topology_hash) == 64

    def test_unified_cache_near_match_uses_tensors(self):
        pytest.importorskip("torch")
        import tempfile

        from isonome.core.unified_calibration_cache import (
            UnifiedCacheEntry,
            UnifiedCacheKey,
            UnifiedCalibrationCache,
        )
        from isonome.utils import optional_deps

        torch = optional_deps.torch()
        with tempfile.TemporaryDirectory() as tmp:
            cache = UnifiedCalibrationCache(root_dir=tmp)
            key = UnifiedCacheKey(
                topology_hash="a" * 64, task_type="reach", vla_version="v1"
            )
            vec = torch.zeros(32)
            vec[0] = 1.0
            cache.put(
                key,
                UnifiedCacheEntry(kernel_path="kernel.bin", certified=True),
                topology_vector=vec,
            )
            matches = cache.find_near_matches(key, vec, epsilon=0.5)
            assert len(matches) == 1
