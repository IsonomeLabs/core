"""DEP-045: a URDF is required for the body mapping, not for constructing an Agent.

``SomaConfig.urdf_path`` defaults to ``None``.  ``Agent(AppConfig())``
constructs and boots without a body; the first path that needs the body
(joint count, morphology, kernel hash, perceive) raises ``MissingURDFError``
naming ``soma.urdf_path`` instead of parsing ``Path("") == "."``.  And
``isonome init`` writes ``urdf/robot.urdf`` so the scaffold's own config
resolves and its own test passes.
"""

from __future__ import annotations

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
EXAMPLE_URDF = REPO / "examples" / "robot_arm.urdf"


class TestMissingURDFErrorIsNamed:
    def test_subclasses_file_not_found(self):
        from isonome.core.layers.soma import MissingURDFError

        assert issubclass(MissingURDFError, FileNotFoundError)

    def test_none_and_empty_string_raise_naming_the_key(self):
        from isonome.core.layers.soma import MissingURDFError, NaiveMapper

        for value in (None, Path(""), Path("   ")):
            with pytest.raises(MissingURDFError) as exc:
                NaiveMapper(value)
            assert "soma.urdf_path" in str(exc.value)

    def test_missing_file_and_directory_raise_named_error(self, tmp_path):
        from isonome.core.layers.soma import MissingURDFError, NaiveMapper

        with pytest.raises(MissingURDFError) as exc:
            NaiveMapper(tmp_path / "nope.urdf")
        assert "soma.urdf_path" in str(exc.value)

        # Path("") == "." used to surface as IsADirectoryError from ET.parse
        with pytest.raises(MissingURDFError) as exc:
            NaiveMapper(tmp_path)
        assert "soma.urdf_path" in str(exc.value)
        assert isinstance(exc.value, MissingURDFError)


class TestZeroConfigAgent:
    def test_soma_config_default_is_none(self):
        from isonome.core.config import SomaConfig

        assert SomaConfig().urdf_path is None

    def test_agent_constructs_without_a_urdf(self, tmp_path, monkeypatch):
        from isonome.core.agent import Agent
        from isonome.core.config import AppConfig

        monkeypatch.chdir(tmp_path)
        agent = Agent(AppConfig())
        assert agent.soma.has_urdf is False
        assert agent.soma.urdf_path is None

    @pytest.mark.asyncio
    async def test_agent_boots_and_shuts_down_without_a_urdf(self, tmp_path, monkeypatch):
        from isonome.core.agent import Agent
        from isonome.core.config import AppConfig
        from isonome.core.safety import AgentMode

        monkeypatch.chdir(tmp_path)
        agent = Agent(AppConfig())
        await agent.boot()
        assert agent.mode == AgentMode.IDLE
        await agent.shutdown()
        assert agent.mode == AgentMode.IDLE

    def test_body_paths_raise_naming_the_key(self, tmp_path, monkeypatch):
        from isonome.core.agent import Agent
        from isonome.core.config import AppConfig
        from isonome.core.layers.soma import MissingURDFError

        monkeypatch.chdir(tmp_path)
        soma = Agent(AppConfig()).soma
        for call in (soma.perceive, soma.observe_result, lambda: soma.morphology,
                     lambda: soma.topology_vector, soma._robot_hash):
            with pytest.raises(MissingURDFError) as exc:
                call()
            assert "soma.urdf_path" in str(exc.value)

    def test_missing_configured_urdf_raises_named_error(self, tmp_path, monkeypatch):
        from isonome.core.agent import Agent
        from isonome.core.config import AppConfig
        from isonome.core.layers.soma import MissingURDFError

        monkeypatch.chdir(tmp_path)
        with pytest.raises(MissingURDFError) as exc:
            Agent(AppConfig(soma={"urdf_path": "my_robot.urdf"}))
        assert "soma.urdf_path" in str(exc.value)
        assert "my_robot.urdf" in str(exc.value)


class TestSomaLayerWithAndWithoutUrdf:
    def test_empty_string_is_treated_as_unset(self):
        from isonome.core.layers.soma import SomaLayer

        soma = SomaLayer(urdf_path="")
        assert soma.has_urdf is False
        assert soma.urdf_path is None

    def test_configured_urdf_still_maps_and_perceives(self):
        from isonome.core.layers.soma import NaiveMapper, SomaLayer

        soma = SomaLayer(urdf_path=EXAMPLE_URDF)
        assert soma.has_urdf is True
        assert soma.naive_mapper.joint_count == NaiveMapper(EXAMPLE_URDF).joint_count
        raw = soma.perceive()
        assert raw.proprioception.shape == (soma.naive_mapper.joint_count,)
        assert soma.morphology.total_joints == soma.naive_mapper.joint_count

    def test_layer_with_missing_urdf_raises_at_construction(self, tmp_path):
        from isonome.core.layers.soma import MissingURDFError, SomaLayer

        with pytest.raises(MissingURDFError):
            SomaLayer(urdf_path=tmp_path / "absent.urdf")


class TestInitScaffoldWritesURDF:
    def test_init_writes_a_parsable_urdf_the_config_points_at(self, tmp_path, monkeypatch):
        from isonome.core.config import AppConfig
        from isonome.core.layers.soma import NaiveMapper

        monkeypatch.chdir(tmp_path)
        from typer.testing import CliRunner

        from isonome.cli import app as cli_app

        result = CliRunner().invoke(cli_app, ["init", "demo"], catch_exceptions=False)
        assert result.exit_code == 0
        root = tmp_path / "demo"
        urdf = root / "urdf" / "robot.urdf"
        assert urdf.exists()

        config = AppConfig.from_yaml(root / "config.yaml")
        assert config.soma.urdf_path == "urdf/robot.urdf"
        assert (root / config.soma.urdf_path).resolve() == urdf.resolve()

        joints = ET.parse(urdf).getroot().findall("joint")
        actuated = [j for j in joints if j.get("type", "fixed") != "fixed"]
        assert len(actuated) == 3
        assert NaiveMapper(urdf).joint_count == len(actuated)

    def test_scaffold_agent_constructs_with_its_own_config(self, tmp_path, monkeypatch):
        from typer.testing import CliRunner

        from isonome.cli import app as cli_app
        from isonome.core.agent import Agent
        from isonome.core.config import AppConfig

        monkeypatch.chdir(tmp_path)
        CliRunner().invoke(cli_app, ["init", "demo"], catch_exceptions=False)
        root = tmp_path / "demo"
        config = AppConfig.from_yaml(root / "config.yaml")
        monkeypatch.chdir(root)
        agent = Agent(config)
        assert agent.soma.has_urdf is True
        assert agent.soma.naive_mapper.joint_count == 3

    def test_scaffold_test_passes_out_of_the_box(self, tmp_path):
        from typer.testing import CliRunner

        from isonome.cli import app as cli_app

        cwd = Path.cwd()
        try:
            import os

            os.chdir(tmp_path)
            result = CliRunner().invoke(cli_app, ["init", "demo"], catch_exceptions=False)
            assert result.exit_code == 0
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "tests", "-q", "--no-header"],
                capture_output=True, text=True, cwd=str(tmp_path / "demo"),
                timeout=300, check=False,
            )
            assert proc.returncode == 0, (proc.stdout + proc.stderr)[-2000:]
            assert "passed" in proc.stdout
        finally:
            os.chdir(cwd)

    def test_zero_config_constructs_in_an_empty_directory(self, tmp_path):
        proc = subprocess.run(
            [sys.executable, "-c",
             "from isonome.core.config import AppConfig\n"
             "from isonome.core.agent import Agent\n"
             "a = Agent(AppConfig())\n"
             "assert a.soma.has_urdf is False\n"
             "print('CONSTRUCTED')"],
            capture_output=True, text=True, cwd=str(tmp_path), timeout=180, check=False,
        )
        assert proc.returncode == 0, proc.stderr[-1500:]
        assert "CONSTRUCTED" in proc.stdout
