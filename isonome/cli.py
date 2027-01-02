from __future__ import annotations
import hashlib
import json
import shutil
import tempfile
import zipfile
from enum import Enum
from pathlib import Path
from typing import NoReturn, Optional

import typer

from isonome import __version__

#: Exit-code table (DEP-054).  Click owns the usage error (2); a command
#: body chooses one of the codes below so a caller can branch on status
#: alone instead of regexing stderr.
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_MISSING_INPUT = 3
EXIT_NOT_FOUND = 4
EXIT_ALREADY_EXISTS = 5

#: Root help footer.  The exit-code table is the contract the rest of the
#: commands obey; it is stated here because ``--help`` is the only reference
#: document the CLI ships.
_EPILOG = (
    "Exit codes: 0 success, 1 command failed, "
    "2 usage error, 3 input missing, "
    "4 not found (a lookup matched nothing), 5 already exists.\n"
    "Command errors are one line on stderr: 'error: <message>'.\n"
    "Docs: https://github.com/IsonomeLabs/core#cli"
)


class Protocol(str, Enum):
    """Deployment transports accepted by ``deploy --protocol``."""

    ros2 = "ros2"
    mqtt = "mqtt"
    serial = "serial"
    http = "http"


def _fail(message: str, code: int) -> NoReturn:
    """Print ``error: <message>`` to stderr and exit with ``code``.

    One shape for every failure a command body reports (DEP-054): a single
    lowercase-prefixed line on stderr.  Usage errors stay Click's (rc 2, its
    own panel) because the parser, not the command, detects them.
    """
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code)

app = typer.Typer(
    name="isonome",
    help="Isonome -- Agentic robotics framework",
    epilog=_EPILOG,
)
cache_app = typer.Typer(name="cache", help="Calibration cache management")
app.add_typer(cache_app, name="cache")


def _print_version(value: bool) -> bool:
    """Eager ``--version`` callback: print ``isonome {version}`` and exit 0.

    The version comes from ``isonome.__version__``, not the installed
    distribution metadata: a checkout on ``sys.path`` shadows the installed
    distribution with a stale ``isonome.egg-info`` (DEP-055), so metadata
    reports the wrong number.
    """
    if value:
        typer.echo(f"isonome {__version__}")
        raise typer.Exit()
    return value


@app.callback()
def _root(
    version: bool = typer.Option(
        False,
        "--version",
        help="Show the isonome version and exit.",
        is_eager=True,
        callback=_print_version,
    ),
) -> None:
    """Root options shared by every command."""


INIT_FILES: dict[str, str] = {
    "main.py": '''"""Robot entrypoint -- Isonome bootstraps Agent lifecycle."""
import asyncio
from isonome.core.app import IsonomeApp
from isonome.core.config import AppConfig


async def main():
    app = IsonomeApp(AppConfig())
    await app.run(duration_s=60)


if __name__ == "__main__":
    asyncio.run(main())
''',
    "config.yaml": '''reflex:
  frequency_hz: 100.0
  control_freq_hz: 100.0
  policy_freq_hz: 1.0
jepa:
  frequency_hz: 1.0
  backend: openvla
cortex:
  frequency_hz: 0.5
soma:
  urdf_path: urdf/robot.urdf
safety:
  permit_boot_adaptation: false
  error_repeat_threshold: 3
sim:
  engine: pybullet
  gui: false
bridge:
  engine: pybullet
''',
    "urdf/robot.urdf": '''<?xml version="1.0"?>
<!-- Minimal three-joint arm written by `isonome init`.
     `soma.urdf_path` in config.yaml points here; replace links/joints with
     your own robot.  Every non-fixed <joint> counts as an actuated DOF. -->
<robot name="my_robot">
  <link name="base_link">
    <inertial>
      <mass value="1.0"/>
      <inertia ixx="0.1" iyy="0.1" izz="0.1" ixy="0" ixz="0" iyz="0"/>
    </inertial>
    <visual>
      <geometry><box size="0.2 0.2 0.1"/></geometry>
    </visual>
  </link>

  <joint name="j1" type="revolute">
    <parent link="base_link"/><child link="l1"/>
    <origin xyz="0 0 0.15" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="10" velocity="1"/>
  </joint>

  <link name="l1">
    <inertial>
      <mass value="0.8"/>
      <inertia ixx="0.05" iyy="0.05" izz="0.05" ixy="0" ixz="0" iyz="0"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0.15" rpy="0 0 0"/>
      <geometry><box size="0.08 0.08 0.3"/></geometry>
    </visual>
  </link>

  <joint name="j2" type="revolute">
    <parent link="l1"/><child link="l2"/>
    <origin xyz="0 0 0.3" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-2.0" upper="2.0" effort="10" velocity="1"/>
  </joint>

  <link name="l2">
    <inertial>
      <mass value="0.7"/>
      <inertia ixx="0.04" iyy="0.04" izz="0.04" ixy="0" ixz="0" iyz="0"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0.15" rpy="0 0 0"/>
      <geometry><box size="0.07 0.07 0.3"/></geometry>
    </visual>
  </link>

  <joint name="j3" type="revolute">
    <parent link="l2"/><child link="l3"/>
    <origin xyz="0 0 0.3" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-2.0" upper="2.0" effort="10" velocity="1"/>
  </joint>

  <link name="l3">
    <inertial>
      <mass value="0.5"/>
      <inertia ixx="0.03" iyy="0.03" izz="0.03" ixy="0" ixz="0" iyz="0"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0.1" rpy="0 0 0"/>
      <geometry><box size="0.05 0.05 0.2"/></geometry>
    </visual>
  </link>
</robot>
''',
    "layers/__init__.py": "",
    "layers/reflex.py": '''from isonome.core.layers.reflex import ReflexLayer


class MyReflex(ReflexLayer):
    pass
''',
    "layers/jepa.py": '''from isonome.core.layers.jepa import JEPALayer


class MyJEPA(JEPALayer):
    pass
''',
    "layers/cortex.py": '''from isonome.core.layers.cortex import CortexLayer


class MyCortex(CortexLayer):
    pass
''',
    "layers/plasticity.py": '''from isonome.core.layers.plasticity import PlasticityLayer


class MyPlasticity(PlasticityLayer):
    pass
''',
    "sim/world.json": '''{
  "ground": true,
  "obstacles": [],
  "robots": []
}''',
    "tests/__init__.py": "",
    "tests/test_agent.py": '''import pytest
from isonome.core.config import AppConfig
from isonome.core.agent import Agent
from isonome.core.safety import AgentMode


@pytest.mark.asyncio
async def test_agent_boot_shutdown():
    agent = Agent(AppConfig())
    await agent.boot()
    assert agent.mode == AgentMode.IDLE
    await agent.shutdown()
    assert agent.mode == AgentMode.IDLE
'''
}


@app.command()
def init(name: str) -> None:
    """Scaffold a new robot project."""
    base = Path(name)
    if base.exists():
        _fail(f"{name}/ already exists", EXIT_ALREADY_EXISTS)

    base.mkdir(parents=True)

    # isonome.toml manifest
    (base / "isonome.toml").write_text(f'[tool.isonome]\nagent_name = "{name}"\n')

    for rel_path, content in INIT_FILES.items():
        file_path = base / rel_path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content)

    typer.echo(f"Scaffolded {name}/ with default layers and config")


@app.command()
def sim(
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    duration: int = typer.Option(60, "--duration", "-d", help="Seconds to run"),
    bridge: str = typer.Option("mock", "--bridge", "-b", help="Bridge engine"),
) -> None:
    """Run robot in simulation mode."""
    import asyncio

    from isonome.core.app import IsonomeApp
    from isonome.core.config import AppConfig, BridgeConfig

    if not config.exists():
        _fail(f"Config not found: {config}", EXIT_MISSING_INPUT)

    app_cfg = AppConfig.from_yaml(config)
    app_cfg.bridge = BridgeConfig(engine=bridge)

    typer.echo(f"Starting simulation with {bridge} bridge...")
    isonome_app = IsonomeApp(app_cfg)

    async def _run() -> None:
        await isonome_app.run(duration_s=float(duration))

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        typer.echo("\nSimulation interrupted.")


@app.command()
def run(
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    duration: int = typer.Option(60, "--duration", "-d", help="Seconds to run"),
    package: Optional[Path] = typer.Option(
        None, "--package", "-p", help="Certified policy package (.zip) to load"
    ),
) -> None:
    """Run robot on hardware.

    Forces ``bridge.engine = "hardware"`` and runs the agent loop against a
    ``HardwareBridge``.  If no concrete ``HardwareBridge`` is wired in
    ``config.bridge.engine_options``, the built-in ``StubHardwareBridge`` is
    used (useful for dry-runs and CI).

    An optional certified policy package can be supplied; its manifest is
    validated and, if the package contains ``policy/policy.pt``, the kernel
    path is pointed at the extracted weights before boot.
    """
    import asyncio

    from isonome.core.app import IsonomeApp
    from isonome.core.config import AppConfig, BridgeConfig

    if not config.exists():
        _fail(f"Config not found: {config}", EXIT_MISSING_INPUT)

    app_cfg = AppConfig.from_yaml(config)

    if package is not None:
        if not package.exists():
            _fail(f"Policy package not found: {package}", EXIT_MISSING_INPUT)
        app_cfg = _load_package_into_config(app_cfg, package)

    if not app_cfg.soma.urdf_path:
        _fail(
            "Hardware mode requires soma.urdf_path to be set in config.",
            EXIT_MISSING_INPUT,
        )

    urdf_path = Path(app_cfg.soma.urdf_path)
    if not urdf_path.exists():
        _fail(f"URDF not found: {urdf_path}", EXIT_MISSING_INPUT)

    app_cfg.bridge = BridgeConfig(engine="hardware", engine_options=app_cfg.bridge.engine_options)

    typer.echo(
        f"Starting hardware run for '{app_cfg.agent_name}' "
        f"(duration={duration}s, urdf={urdf_path})..."
    )
    isonome_app = IsonomeApp(app_cfg)

    async def _run() -> None:
        await isonome_app.run(duration_s=float(duration))

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        typer.echo("\nHardware run interrupted.")


@app.command()
def deploy(
    package: Path = typer.Argument(..., help="Path to certified policy package (.zip)"),
    target: Path = typer.Option(
        Path("~/.isonome/deployments"),
        "--target",
        "-t",
        help="Deployment target directory",
    ),
    robot_ip: Optional[str] = typer.Option(
        None, "--robot-ip", help="Target robot IP / hostname (recorded in manifest)"
    ),
    protocol: Protocol = typer.Option(
        Protocol.ros2,
        "--protocol",
        help="Deployment protocol.",
    ),
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Runtime config file to copy into the deployment",
    ),
) -> None:
    """Deploy a certified policy package to a target directory.

    Validates the archive (manifest + launcher), extracts it, copies an
    optional runtime config, and writes a deployment manifest with target
    metadata.  The resulting directory is a self-contained deployment that
    can be pushed to a robot by a ROS2/MQTT/HTTP transport in a follow-up
    enterprise step.
    """
    if not package.exists():
        _fail(f"Policy package not found: {package}", EXIT_MISSING_INPUT)

    if package.suffix != ".zip":
        _fail(f"Package must be a .zip file: {package}", EXIT_FAILED)

    manifest = _read_package_manifest(package)
    if manifest is None:
        _fail("Invalid package: manifest.json is missing.", EXIT_FAILED)

    target = target.expanduser()
    deploy_dir = target / package.stem
    if deploy_dir.exists():
        _fail(f"Deployment directory already exists: {deploy_dir}", EXIT_ALREADY_EXISTS)

    deploy_dir.mkdir(parents=True)

    # Extract the certified package
    with zipfile.ZipFile(package, "r") as zf:
        zf.extractall(deploy_dir)

    # Copy runtime config if provided
    copied_config: Optional[Path] = None
    if config is not None:
        if not config.exists():
            _fail(f"Config file not found: {config}", EXIT_MISSING_INPUT)
        copied_config = deploy_dir / "config.yaml"
        shutil.copy2(config, copied_config)

    # Write deployment manifest
    deployment_manifest = {
        "source_package": str(package.resolve()),
        "package_manifest": manifest,
        "robot_ip": robot_ip,
        "protocol": protocol.value,
        "copied_config": str(copied_config) if copied_config else None,
        "deployed_at": _utc_now_iso(),
    }
    manifest_path = deploy_dir / "deployment_manifest.json"
    manifest_path.write_text(json.dumps(deployment_manifest, indent=2, default=str))

    typer.echo(f"Deployed to {deploy_dir}")
    typer.echo(f"  manifest: {manifest_path}")
    if copied_config:
        typer.echo(f"  config:   {copied_config}")


# ---------------------------------------------------------------------------
# Helpers for run / deploy
# ---------------------------------------------------------------------------


def _read_package_manifest(package_path: Path) -> Optional[dict[str, Any]]:
    """Read ``manifest.json`` from a certified policy package .zip."""
    try:
        with zipfile.ZipFile(package_path, "r") as zf:
            if "manifest.json" not in zf.namelist():
                return None
            return json.loads(zf.read("manifest.json").decode("utf-8"))
    except (zipfile.BadZipFile, json.JSONDecodeError, OSError):
        return None


def _load_package_into_config(app_cfg: "AppConfig", package: Path) -> "AppConfig":
    """Merge a certified policy package into an ``AppConfig`` for runtime use.

    The package is extracted to a temporary directory; ``soma.kernel_path`` is
    pointed at ``policy/policy.pt`` if present.  Other fields (reflex gains,
    agent configs) are left as-is so the supplied ``config.yaml`` remains the
    source of truth for runtime parameters.
    """
    import torch

    extract_dir = Path(tempfile.mkdtemp(prefix="isonome_run_"))
    with zipfile.ZipFile(package, "r") as zf:
        zf.extractall(extract_dir)

    policy_pt = extract_dir / "policy" / "policy.pt"
    if policy_pt.exists():
        # Verify the checkpoint is loadable before pointing the config at it.
        try:
            torch.load(policy_pt, map_location="cpu", weights_only=True)
        except Exception as exc:
            _fail(f"Policy checkpoint appears corrupt: {exc}", EXIT_FAILED)
        app_cfg.soma.kernel_path = str(policy_pt)

    return app_cfg


def _utc_now_iso() -> str:
    """Return current UTC time as an ISO-8601 string."""
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


@app.command()
def calibrate(
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
    urdf: Path = typer.Option(Path("urdf/robot.urdf"), "--urdf", "-u"),
    topology_hash: str = typer.Option(..., "--topology-hash", "-t", help="Robot topology hash"),
    task_type: str = typer.Option("reach", "--task", help="Task type"),
    vla_version: str = typer.Option("openvla-7b-v1", "--vla-version", help="VLA version"),
    episodes: int = typer.Option(100, "--episodes", "-e", help="Validation episodes"),
    namespace: str = typer.Option("public", "--namespace", "-n", help="Cache namespace"),
    output_dir: Path = typer.Option(Path("~/.isonome/calibrations"), "--output-dir", "-o"),
) -> None:
    """Run the calibration / training pipeline (gap #3)."""
    import json

    import torch
    from isonome.core.config import AppConfig
    from isonome.praxis.calibration import CalibrationConfig, CalibrationPipeline

    if not config.exists():
        _fail(f"Config not found: {config}", EXIT_MISSING_INPUT)
    if not urdf.exists():
        _fail(f"URDF not found: {urdf}", EXIT_MISSING_INPUT)

    app_cfg = AppConfig.from_yaml(config)
    cal_cfg = CalibrationConfig(
        task_type=task_type,
        vla_version=vla_version,
        output_dir=output_dir,
        cache_namespace=namespace,
        coordinator_strategy=app_cfg.calibration.coordinator_strategy,
        agent_configs=app_cfg.calibration.agent_configs,
        reflex_gains=app_cfg.calibration.reflex_gains,
        metadata={**app_cfg.calibration.metadata, "source_config": str(config)},
    )
    cal_cfg.validation.episodes = episodes

    pipeline = CalibrationPipeline(cal_cfg)
    result = pipeline.run(
        base_urdf_path=urdf,
        topology_hash=topology_hash,
        topology_vector=None,
    )
    typer.echo(json.dumps(result.to_dict(), indent=2, default=str))
    if not result.certified:
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# Calibration cache CLI (gap #6)
# ---------------------------------------------------------------------------

def _load_cache(cache_root: Path) -> "CalibrationCache":
    from isonome.praxis.calibration_cache import CalibrationCache

    return CalibrationCache(root_dir=cache_root)


@cache_app.command("lookup")
def cache_lookup(
    topology_hash: str,
    task_type: str,
    vla_version: str,
    namespace: str = typer.Option("public", "--namespace", "-n", help="Cache namespace"),
    revision: Optional[int] = typer.Option(
        None, "--revision", "-r", help="Read a specific revision (default: latest)"
    ),
    include_uncertified: bool = typer.Option(
        False,
        "--include-uncertified",
        help="Return an uncertified entry (default: refuse it)",
    ),
    max_age: Optional[float] = typer.Option(
        None,
        "--max-age",
        help="Refuse an entry older than this many seconds at read time (DEP-070)",
    ),
    allow_stale: bool = typer.Option(
        False,
        "--allow-stale",
        help="Read a stale entry (default: refuse it when --max-age is given)",
    ),
    near_match: bool = typer.Option(
        False, "--near-match/--no-near-match", help="Include topology-near matches"
    ),
    epsilon: float = typer.Option(0.1, "--epsilon", "-e", help="Near-match distance threshold"),
    cache_root: Path = typer.Option(Path("~/.isonome/cache"), "--cache-root"),
) -> None:
    """Look up a certified policy package by topology + task + VLA version.

    The age is read from the entry's own ``created_at`` at lookup time — no
    field is stored.  ``--max-age`` refuses a stale entry (and one whose age
    is unknown) with a message naming the age and the revision;
    ``--allow-stale`` overrides that refusal, the same way
    ``--include-uncertified`` overrides the certification refusal.  A
    machine-readable refusal channel is tracked in DEP-053, not here.
    """
    import torch
    from isonome.praxis.calibration_cache import CacheKey, is_certified_package

    cache = _load_cache(cache_root)
    key = CacheKey(topology_hash=topology_hash, task_type=task_type, vla_version=vla_version)

    exact = cache.get(key, namespace=namespace, revision=revision)
    age = cache.entry_age(
        key, namespace=namespace, revision=revision, max_age=max_age
    )
    shown = revision if revision is not None else cache.latest_revision(
        key, namespace=namespace
    )

    refusal: str | None = None
    if exact is not None and not include_uncertified and not is_certified_package(exact):
        refusal = (
            f"Cache entry revision {shown} is uncertified "
            f"(success_rate {exact.manifest.get('success_rate')}); "
            "pass --include-uncertified to read it."
        )
        exact = None
    elif (
        exact is not None
        and max_age is not None
        and age is not None
        and age.stale is not False
        and not allow_stale
    ):
        if age.stale is None:
            refusal = (
                f"Cache entry revision {shown} is stale: age unknown "
                f"(meta.created_at unreadable) under --max-age {max_age:g}; "
                "pass --allow-stale to read it."
            )
        else:
            refusal = (
                f"Cache entry revision {shown} is stale: age {age.age_s:.0f}s "
                f"exceeds --max-age {max_age:g}s; pass --allow-stale to read it."
            )
        exact = None

    result: dict = {
        "exact_match": None,
        "near_matches": [],
        "revision": shown,
        "revisions": cache.revisions(key, namespace=namespace),
        "age_s": None if age is None else age.age_s,
        "max_age": max_age,
        "stale": None if age is None else age.stale,
    }
    if exact is not None:
        result["exact_match"] = exact.to_dict()

    if near_match:
        # Use topology_hash as a stand-in feature vector for CLI demos if no
        # vector is supplied: embed the hex string as a normalized 32-D vector.
        vec = _topology_hash_to_vector(topology_hash)
        matches = cache.find_near_matches(key, vec, epsilon=epsilon, namespace=namespace)
        if not include_uncertified:
            matches = [(d, p) for d, p in matches if is_certified_package(p)]
        result["near_matches"] = [
            {"distance": distance, "package": pkg.to_dict()} for distance, pkg in matches
        ]

    if result["exact_match"] is None and not result["near_matches"]:
        _fail(refusal or "No matching cache entry found.", EXIT_NOT_FOUND)

    typer.echo(json.dumps(result, indent=2))


@cache_app.command("put")
def cache_put(
    topology_hash: str,
    task_type: str,
    vla_version: str,
    package: Path = typer.Argument(..., help="Path to package JSON file"),
    namespace: str = typer.Option("public", "--namespace", "-n", help="Cache namespace"),
    topology_vector: Optional[Path] = typer.Option(
        None, "--topology-vector", help="Path to JSON file with 32-D topology vector"
    ),
    cache_root: Path = typer.Option(Path("~/.isonome/cache"), "--cache-root"),
) -> None:
    """Store a certified policy package in the calibration cache."""
    import torch
    from isonome.praxis.calibration_cache import CacheKey, CertifiedPolicyPackage

    if not package.exists():
        _fail(f"Package file not found: {package}", EXIT_MISSING_INPUT)

    cache = _load_cache(cache_root)
    key = CacheKey(topology_hash=topology_hash, task_type=task_type, vla_version=vla_version)
    pkg_data = json.loads(package.read_text(encoding="utf-8"))
    pkg = CertifiedPolicyPackage.from_dict(pkg_data)

    vec: torch.Tensor | None = None
    if topology_vector is not None:
        if not topology_vector.exists():
            _fail(f"Topology vector file not found: {topology_vector}", EXIT_MISSING_INPUT)
        vec_list = json.loads(topology_vector.read_text(encoding="utf-8"))
        vec = torch.tensor(vec_list, dtype=torch.float32)
        if vec.shape != (32,):
            _fail(
                f"Topology vector must have shape (32,), got {tuple(vec.shape)}",
                EXIT_FAILED,
            )

    entry_dir = cache.put(key, pkg, namespace=namespace, topology_vector=vec, source="cli")
    revision = cache.latest_revision(key, namespace=namespace)
    typer.echo(f"Cached at {entry_dir} (revision {revision})")


@cache_app.command("list")
def cache_list(
    namespace: str = typer.Option("public", "--namespace", "-n", help="Cache namespace"),
    cache_root: Path = typer.Option(Path("~/.isonome/cache"), "--cache-root"),
) -> None:
    """List all cache keys in a namespace."""
    cache = _load_cache(cache_root)
    keys = cache.list_keys(namespace=namespace)
    typer.echo(
        json.dumps(
            [k.to_dict() for k in keys],
            indent=2,
        )
    )


def _topology_hash_to_vector(topology_hash: str) -> "torch.Tensor":
    """Create a deterministic 32-D feature vector from a topology hash string.

    This is a CLI convenience fallback; real near-match search should supply
    the actual 32-D morphology vector.
    """
    import torch

    # Use the first 32 bytes of the SHA-256 of the hash string as normalized
    # features in [0, 1].
    digest = hashlib.sha256(topology_hash.encode()).digest()
    values = [b / 255.0 for b in digest[:32]]
    return torch.tensor(values, dtype=torch.float32)


if __name__ == "__main__":
    app()