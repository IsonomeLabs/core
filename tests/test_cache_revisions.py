"""DEP-058: revisions, history, and the guarded write path of the praxis cache.

The cache used to be a mutable single slot: ``put`` on an occupied key
rewrote ``meta.json``/``package.json`` in place, so an uncertified
re-calibration destroyed the certified package for that
topology+task+VLA, and nothing recorded that it had happened.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from isonome.cli import app
from isonome.praxis.calibration_cache import (
    CacheKey,
    CalibrationCache,
    CertifiedPolicyPackage,
    is_certified_package,
)

KEY = CacheKey(topology_hash="abc123", task_type="reach", vla_version="openvla-7b")


def _package(certified: bool, success_rate: float) -> CertifiedPolicyPackage:
    return CertifiedPolicyPackage(
        manifest={
            "task": "reach",
            "certified": certified,
            "success_rate": success_rate,
        },
        sim_metrics={"validation": {"certified": certified, "success_rate": success_rate}},
        policy_package_path=f"/tmp/pkg-{success_rate}.zip",
    )


@pytest.fixture
def cache(tmp_path: Path) -> CalibrationCache:
    return CalibrationCache(root_dir=tmp_path / "cache")


class TestRevisions:
    def test_first_put_is_revision_one(self, cache: CalibrationCache) -> None:
        cache.put(KEY, _package(True, 0.994))
        assert cache.latest_revision(KEY) == 1
        assert cache.revisions(KEY) == [1]

    def test_second_put_keeps_the_first_readable(self, cache: CalibrationCache) -> None:
        cache.put(KEY, _package(True, 0.994))
        cache.put(KEY, _package(False, 0.62))

        assert cache.latest_revision(KEY) == 2
        assert cache.revisions(KEY) == [1, 2]

        latest = cache.get(KEY)
        assert latest is not None and latest.manifest["success_rate"] == 0.62

        first = cache.get(KEY, revision=1)
        assert first is not None
        assert first.manifest["success_rate"] == 0.994
        assert first.manifest["certified"] is True

    def test_previous_revision_lands_on_disk_under_revisions(self, cache: CalibrationCache) -> None:
        cache.put(KEY, _package(True, 0.994))
        cache.put(KEY, _package(False, 0.62))

        entry = cache.root / "public" / KEY.sha256()
        assert sorted(p.name for p in entry.iterdir()) == [
            "history.jsonl",
            "meta.json",
            "package.json",
            "revisions",
        ]
        archived = entry / "revisions" / "1"
        assert sorted(p.name for p in archived.iterdir()) == ["meta.json", "package.json"]
        archived_pkg = json.loads((archived / "package.json").read_text(encoding="utf-8"))
        assert archived_pkg["manifest"]["success_rate"] == 0.994

    def test_three_puts_keep_both_archives(self, cache: CalibrationCache) -> None:
        for rate in (0.994, 0.62, 0.71):
            cache.put(KEY, _package(rate >= 0.99, rate))
        assert cache.revisions(KEY) == [1, 2, 3]
        assert cache.get(KEY, revision=1).manifest["success_rate"] == 0.994
        assert cache.get(KEY, revision=2).manifest["success_rate"] == 0.62
        assert cache.get(KEY).manifest["success_rate"] == 0.71

    def test_meta_records_the_revision(self, cache: CalibrationCache) -> None:
        cache.put(KEY, _package(True, 0.994))
        cache.put(KEY, _package(False, 0.62))
        meta = json.loads((cache.root / "public" / KEY.sha256() / "meta.json").read_text())
        assert meta["revision"] == 2
        archived_meta = json.loads(
            (cache.root / "public" / KEY.sha256() / "revisions" / "1" / "meta.json").read_text()
        )
        assert archived_meta["revision"] == 1

    def test_unknown_revision_is_none(self, cache: CalibrationCache) -> None:
        cache.put(KEY, _package(True, 0.994))
        assert cache.get(KEY, revision=0) is None
        assert cache.get(KEY, revision=2) is None
        assert cache.get(KEY, revision=-1) is None

    def test_no_entry_has_no_revisions(self, cache: CalibrationCache) -> None:
        assert cache.latest_revision(KEY) is None
        assert cache.revisions(KEY) == []
        assert cache.get(KEY, revision=1) is None
        assert cache.history(KEY) == []

    def test_a_legacy_entry_without_a_revision_is_readable_and_archived_on_put(
        self, cache: CalibrationCache
    ) -> None:
        # A pre-058 payload: meta.json with no "revision" key, no revisions/.
        entry = cache.root / "public" / KEY.sha256()
        entry.mkdir(parents=True)
        (entry / "meta.json").write_text(
            json.dumps({"key": KEY.to_dict(), "created_at": 1.0, "namespace": "public"}),
            encoding="utf-8",
        )
        (entry / "package.json").write_text(
            json.dumps(_package(True, 0.994).to_dict()), encoding="utf-8"
        )

        assert cache.latest_revision(KEY) == 1
        legacy = cache.get(KEY)
        assert legacy is not None and legacy.manifest["success_rate"] == 0.994
        assert cache.get(KEY, revision=1) is not None

        cache.put(KEY, _package(False, 0.62))
        assert cache.revisions(KEY) == [1, 2]
        assert cache.get(KEY, revision=1).manifest["success_rate"] == 0.994

    def test_namespaces_are_independent(self, cache: CalibrationCache) -> None:
        cache.put(KEY, _package(True, 0.994))
        cache.put(KEY, _package(False, 0.62), namespace="private")
        assert cache.revisions(KEY) == [1]
        assert cache.revisions(KEY, namespace="private") == [1]
        assert cache.get(KEY).manifest["certified"] is True
        assert cache.get(KEY, namespace="private").manifest["certified"] is False


class TestHistory:
    def test_one_line_per_put(self, cache: CalibrationCache) -> None:
        cache.put(KEY, _package(True, 0.994), source="calibration_pipeline")
        cache.put(KEY, _package(False, 0.62), source="cli")
        records = cache.history(KEY)
        assert [r["revision"] for r in records] == [1, 2]
        assert [r["certified"] for r in records] == [True, False]
        assert [r["success_rate"] for r in records] == [0.994, 0.62]
        assert [r["source"] for r in records] == ["calibration_pipeline", "cli"]
        assert records[0]["archived_previous"] is None
        assert records[1]["archived_previous"] == 1
        assert all(r["ts"] > 0 for r in records)
        assert all(r["key"] == KEY.sha256() for r in records)

    def test_history_is_append_only_on_disk(self, cache: CalibrationCache) -> None:
        cache.put(KEY, _package(True, 0.994))
        path = cache.root / "public" / KEY.sha256() / "history.jsonl"
        lines_after_first = path.read_text(encoding="utf-8").splitlines()
        cache.put(KEY, _package(False, 0.62))
        lines_after_second = path.read_text(encoding="utf-8").splitlines()
        assert lines_after_second[: len(lines_after_first)] == lines_after_first
        assert len(lines_after_second) == 2


class TestCertifiedPredicate:
    def test_manifest_flag_is_the_definition(self) -> None:
        assert is_certified_package(_package(True, 0.994)) is True
        assert is_certified_package(_package(False, 0.994)) is False

    def test_absence_is_not_evidence(self) -> None:
        assert is_certified_package(CertifiedPolicyPackage(manifest={"task": "reach"})) is False
        assert is_certified_package(CertifiedPolicyPackage()) is False

    def test_non_boolean_true_is_not_certified(self) -> None:
        # "yes" / 1 / "true" are truthy but are not the pipeline's `true`.
        for value in ("yes", 1, "true", None):
            pkg = CertifiedPolicyPackage(manifest={"certified": value})
            assert is_certified_package(pkg) is False


class TestCLIRefusesUncertified:
    @pytest.fixture
    def populated(self, tmp_path: Path) -> Path:
        root = tmp_path / "cache"
        cache = CalibrationCache(root_dir=root)
        cache.put(KEY, _package(True, 0.994), source="cli")
        cache.put(KEY, _package(False, 0.62), source="cli")
        return root

    def _lookup(self, root: Path, *extra: str):
        return CliRunner().invoke(
            app,
            [
                "cache", "lookup",
                "--cache-root", str(root),
                "--no-near-match",
                *extra,
                KEY.topology_hash, KEY.task_type, KEY.vla_version,
            ],
        )

    def test_latest_uncertified_is_refused_with_its_revision(self, populated: Path) -> None:
        result = self._lookup(populated)
        assert result.exit_code == 4
        assert result.stdout == ""
        assert "revision 2 is uncertified" in result.output
        assert "0.62" in result.output
        assert "--include-uncertified" in result.output

    def test_include_uncertified_returns_it(self, populated: Path) -> None:
        result = self._lookup(populated, "--include-uncertified")
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout)
        assert data["exact_match"]["manifest"]["certified"] is False
        assert data["exact_match"]["manifest"]["success_rate"] == 0.62
        assert data["revisions"] == [1, 2]

    def test_revision_flag_reads_the_certified_revision(self, populated: Path) -> None:
        result = self._lookup(populated, "--revision", "1")
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout)
        assert data["exact_match"]["manifest"]["certified"] is True
        assert data["exact_match"]["manifest"]["success_rate"] == 0.994
        assert data["revision"] == 1
        assert data["revisions"] == [1, 2]

    def test_a_certified_latest_is_returned_by_default(self, tmp_path: Path) -> None:
        root = tmp_path / "cache"
        CalibrationCache(root_dir=root).put(KEY, _package(True, 0.994))
        result = self._lookup(root)
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout)
        assert data["exact_match"]["manifest"]["certified"] is True

    def test_near_matches_drop_uncertified_packages(self, populated: Path) -> None:
        from isonome.cli import _topology_hash_to_vector

        cache = CalibrationCache(root_dir=populated)
        vec = _topology_hash_to_vector(KEY.topology_hash)
        # Two neighbouring topologies (same task/VLA), one certified, one not.
        for i, certified in enumerate((True, False)):
            neighbour = CacheKey(
                topology_hash=f"neighbour-{i}", task_type=KEY.task_type, vla_version=KEY.vla_version
            )
            cache.put(neighbour, _package(certified, 0.9 if certified else 0.4), topology_vector=vec)

        result = self._lookup_with_near(populated)
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout)
        assert data["exact_match"] is None  # latest of the exact key is uncertified
        assert len(data["near_matches"]) == 1
        assert data["near_matches"][0]["package"]["manifest"]["certified"] is True

    def _lookup_with_near(self, root: Path):
        return CliRunner().invoke(
            app,
            [
                "cache", "lookup",
                "--cache-root", str(root),
                "--near-match",
                KEY.topology_hash, KEY.task_type, KEY.vla_version,
            ],
        )


class TestPipelineWriteGate:
    """The pipeline must not let an uncertified run take the certified slot."""

    @pytest.fixture
    def urdf(self, tmp_path: Path) -> Path:
        path = tmp_path / "robot.urdf"
        path.write_text(
            '<?xml version="1.0"?><robot name="r">'
            '<link name="base"/><link name="arm"/>'
            '<joint name="j1" type="revolute"><parent link="base"/>'
            '<child link="arm"/><limit lower="-1" upper="1" effort="10" velocity="1"/>'
            "</joint></robot>",
            encoding="utf-8",
        )
        return path

    def _run(self, urdf: Path, tmp_path: Path, threshold: float, allow: bool):
        from isonome.praxis.calibration.config import CalibrationConfig
        from isonome.praxis.calibration.pipeline import CalibrationPipeline

        config = CalibrationConfig(
            task_type="reach",
            vla_version="openvla-gate",
            output_dir=tmp_path / "cal",
            cache_namespace="private",
            cache_root=tmp_path / "cache",
            allow_uncertified_cache=allow,
            metadata={"dof": 2},
        )
        config.optimizer.max_generations = 5
        config.optimizer.population_size = 8
        config.validation.episodes = 10
        config.validation.success_rate_threshold = threshold
        config.auto_adjustment.max_iterations = 1
        pipeline = CalibrationPipeline(config)
        return pipeline, pipeline.run(
            base_urdf_path=urdf, topology_hash="de" * 16, topology_vector=None
        )

    def test_uncertified_run_is_not_cached_by_default(self, urdf: Path, tmp_path: Path) -> None:
        pipeline, result = self._run(urdf, tmp_path, 2.0, allow=False)
        assert result.certified is False
        assert result.cache_entry_dir is None
        assert result.package_path is not None  # the .zip is still exported
        assert pipeline._cache.get(result.cache_key, namespace="private") is None
        assert pipeline._cache.history(result.cache_key, namespace="private") == []

    def test_uncertified_run_is_cached_when_opted_in(self, urdf: Path, tmp_path: Path) -> None:
        pipeline, result = self._run(urdf, tmp_path, 2.0, allow=True)
        assert result.certified is False
        assert result.cache_entry_dir is not None
        pkg = pipeline._cache.get(result.cache_key, namespace="private")
        assert pkg is not None and pkg.manifest["certified"] is False
        history = pipeline._cache.history(result.cache_key, namespace="private")
        assert history[-1]["source"] == "calibration_pipeline"
        assert history[-1]["certified"] is False

    def test_certified_then_uncertified_keeps_revision_one(
        self, urdf: Path, tmp_path: Path
    ) -> None:
        """Exit question: the certified package survives an uncertified re-run."""
        pipeline, good = self._run(urdf, tmp_path, 0.0, allow=False)
        assert good.certified is True
        assert pipeline._cache.latest_revision(good.cache_key, namespace="private") == 1

        _, bad = self._run(urdf, tmp_path, 2.0, allow=False)
        assert bad.certified is False
        assert bad.cache_entry_dir is None

        assert pipeline._cache.latest_revision(good.cache_key, namespace="private") == 1
        still = pipeline._cache.get(good.cache_key, namespace="private")
        assert still is not None
        assert still.manifest["certified"] is True
        assert pipeline._cache.get(good.cache_key, namespace="private", revision=1) is not None
