"""Calibration Cache — topology-aware policy package cache.

Addresses architecture gap #6: the architecture specifies a ``Calibration
Cache`` keyed by ``SHA256(topology_hash + task_type + vla_version)`` that
stores certified policy packages.  Previously only a generic ``SemanticCache``
(for Cortex advice strings) existed in ``isonome/llm/cache.py``.

This module implements the cache with:

* Exact-match lookup by topology/task/VLA version.
* Near-match search by topology vector distance (L2).
* Public / private namespaces on disk.
* Write-once revisions: a ``put`` on an occupied key archives the previous
  ``meta.json``/``package.json`` under ``revisions/<n>/`` and increments a
  revision counter, so a later (possibly uncertified) calibration can never
  destroy the artifact that was certified.  ``get(revision=n)`` reads any
  archived revision and ``history.jsonl`` records one line per put (DEP-058).
* A CLI in ``isonome.cli`` for lookup and management.

Example
-------
>>> from isonome.praxis.calibration_cache import CalibrationCache, CacheKey, CertifiedPolicyPackage
>>> cache = CalibrationCache()
>>> key = CacheKey(topology_hash="abc123", task_type="reach", vla_version="openvla-7b")
>>> pkg = CertifiedPolicyPackage(manifest={"task": "reach"})
>>> cache.put(key, pkg)
>>> cache.get(key)
CertifiedPolicyPackage(manifest={'task': 'reach'}, ...)
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from isonome.utils.logging import get_layer_logger
from isonome.utils.optional_deps import torch as _torch

if TYPE_CHECKING:  # annotation-only; torch is an optional (vla) dependency
    import torch


@dataclass(frozen=True)
class CacheKey:
    """Cache key for a certified policy package.

    Composed of ``topology_hash``, ``task_type``, and ``vla_version``,
    matching the architecture spec (Diagram 1) and PRD FR-5.1.
    """

    topology_hash: str
    task_type: str
    vla_version: str

    def sha256(self) -> str:
        """Return the canonical SHA-256 hex digest for this key."""
        payload = f"{self.topology_hash}:{self.task_type}:{self.vla_version}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "topology_hash": self.topology_hash,
            "task_type": self.task_type,
            "vla_version": self.vla_version,
            "sha256": self.sha256(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CacheKey":
        return cls(
            topology_hash=data["topology_hash"],
            task_type=data["task_type"],
            vla_version=data["vla_version"],
        )


@dataclass
class CertifiedPolicyPackage:
    """A certified policy package as stored in the calibration cache.

    Mirrors the artifact list from PRD FR-4.9 / FR-5.3.  Fields are kept
    intentionally loose (dicts + optional paths) so the cache can store
    packages produced by future calibration pipelines without prescribing
    their exact schema.
    """

    manifest: dict[str, Any] = field(default_factory=dict)
    agent_configs: dict[str, Any] = field(default_factory=dict)
    coordinator_config: dict[str, Any] = field(default_factory=dict)
    reflex_gains: dict[str, Any] = field(default_factory=dict)
    sim_metrics: dict[str, Any] = field(default_factory=dict)
    policy_package_path: Optional[str] = None
    certification_video_path: Optional[str] = None
    launcher_path: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CertifiedPolicyPackage":
        return cls(**data)


@dataclass(frozen=True)
class CacheEntryAge:
    """Read-time age of a stored revision — computed, never stored (DEP-070).

    ``created_at`` is the revision's own ``meta.json`` stamp (written by the
    issuer on put); ``age_s`` is ``now - created_at`` at read time.  Nothing
    here is persisted: a pin is a predicate on the read path, not a field in
    the issuer's store (a later ``put`` would overwrite it).

    ``stale`` is ``True`` when ``age_s > max_age``, ``False`` when the entry
    is fresh or no ``max_age`` bound was supplied, and ``None`` when the
    predicate is undecidable because the revision has no readable
    ``created_at`` (absence of a timestamp is not a clean bill).  ``reason``
    is one of ``"fresh"``, ``"max_age_exceeded"``, ``"no_max_age"``,
    ``"unknown_age"``.
    """

    revision: Optional[int]
    created_at: Optional[float]
    age_s: Optional[float]
    max_age: Optional[float]
    stale: Optional[bool]
    reason: str


def is_certified_package(package: CertifiedPolicyPackage) -> bool:
    """Whether a stored package's manifest claims certification.

    Reads the ``certified`` field the calibration pipeline writes into
    ``manifest``.  A package without the field (or with it set to anything
    other than ``True``) is uncertified: absence is not evidence of a
    certification.

    DEP-057 tracks three competing definitions of "certified" in the
    framework; this module-local predicate is the praxis cache's single
    reading until that consolidation lands.
    """
    return package.manifest.get("certified") is True


class CalibrationCache:
    """On-disk calibration cache keyed by topology + task + VLA version.

    Parameters
    ----------
    root_dir:
        Directory that will hold per-namespace cache entries.
    default_namespace:
        Namespace used when none is supplied.  ``"public"`` and ``"private"``
        are the canonical namespaces from PRD FR-5.4.  The open-source
        runtime stores both as plain directories; enterprise deployments are
        expected to layer encryption on top of the ``"private"`` namespace.

    Entry layout
    ------------
    ``<root>/<namespace>/<sha256>/{meta.json,package.json}`` always holds the
    latest revision.  Earlier revisions are archived under
    ``revisions/<n>/{meta.json,package.json}`` and one JSON line per put is
    appended to ``history.jsonl`` (DEP-058).
    """

    DEFAULT_NAMESPACE = "public"
    PRIVATE_NAMESPACE = "private"
    META_FILE = "meta.json"
    PACKAGE_FILE = "package.json"
    REVISIONS_DIR = "revisions"
    HISTORY_FILE = "history.jsonl"

    def __init__(
        self,
        root_dir: str | Path = "~/.isonome/cache",
        default_namespace: str = DEFAULT_NAMESPACE,
    ) -> None:
        self.root = Path(root_dir).expanduser()
        self.default_namespace = default_namespace
        self._logger = get_layer_logger("praxis.calibration_cache")
        self._ensure_namespace(default_namespace)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def put(
        self,
        key: CacheKey,
        package: CertifiedPolicyPackage,
        *,
        namespace: Optional[str] = None,
        topology_vector: Optional[torch.Tensor] = None,
        source: str = "put",
    ) -> Path:
        """Store a policy package in the cache as the next revision.

        A put on an occupied key never destroys the previous artifact: the
        existing ``meta.json``/``package.json`` are copied to
        ``revisions/<previous revision>/`` first and the new entry's
        ``revision`` is incremented.  One line is appended to
        ``history.jsonl`` describing the write.

        Parameters
        ----------
        source:
            Provenance label recorded in the history line, e.g.
            ``"calibration_pipeline"`` or ``"cli"``.

        Returns the path to the on-disk entry directory.
        """
        namespace = namespace or self.default_namespace
        self._ensure_namespace(namespace)
        entry_dir = self._entry_dir(key, namespace)
        entry_dir.mkdir(parents=True, exist_ok=True)

        previous = self._read_meta(entry_dir) or {}
        previous_revision = int(previous.get("revision", 1) or 1)
        archived: Optional[int] = None
        if (entry_dir / self.PACKAGE_FILE).exists():
            archived = previous_revision
            self._archive_revision(entry_dir, previous_revision)
            revision = previous_revision + 1
        else:
            revision = previous_revision

        now = time.time()
        meta = {
            "key": key.to_dict(),
            "created_at": now,
            "namespace": namespace,
            "revision": revision,
            "topology_vector": (
                self._tensor_to_list(topology_vector) if topology_vector is not None else None
            ),
        }

        (entry_dir / self.META_FILE).write_text(
            json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
        )
        (entry_dir / self.PACKAGE_FILE).write_text(
            json.dumps(package.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )
        self._append_history(
            entry_dir,
            {
                "ts": now,
                "revision": revision,
                "certified": is_certified_package(package),
                "success_rate": package.manifest.get("success_rate"),
                "source": source,
                "key": key.sha256(),
                "archived_previous": archived,
            },
        )

        self._logger.info(
            "cache_put",
            extra={
                "namespace": namespace,
                "key": key.sha256()[:16],
                "task_type": key.task_type,
                "vla_version": key.vla_version,
                "revision": revision,
                "certified": is_certified_package(package),
            },
        )
        return entry_dir

    def get(
        self,
        key: CacheKey,
        *,
        namespace: Optional[str] = None,
        revision: Optional[int] = None,
        now: Optional[float] = None,
        max_age: Optional[float] = None,
    ) -> Optional[CertifiedPolicyPackage]:
        """Retrieve a policy package (latest, or an archived ``revision``).

        ``now`` and ``max_age`` are read-time only (DEP-070): the age is
        computed from the selected revision's own ``meta.json:created_at``
        and nothing is written.  With ``max_age`` set, a revision older than
        ``max_age`` seconds at ``now`` (default: wall clock) is refused —
        returns ``None`` — and so is a revision with no readable
        ``created_at`` (an unknown age is not a clean bill).  ``max_age=None``
        (the default) is the pre-DEP-070 read path verbatim.
        """
        if max_age is not None:
            age = self.entry_age(
                key,
                namespace=namespace,
                revision=revision,
                now=now,
                max_age=max_age,
            )
            if age is None or age.stale is not False:
                return None
        namespace = namespace or self.default_namespace
        entry_dir = self._entry_dir(key, namespace)
        latest = self.latest_revision(key, namespace=namespace)
        if latest is None:
            return None
        wanted = latest if revision is None else int(revision)
        if wanted == latest:
            package_path = entry_dir / self.PACKAGE_FILE
        else:
            package_path = entry_dir / self.REVISIONS_DIR / str(wanted) / self.PACKAGE_FILE
        if not package_path.exists():
            return None
        return CertifiedPolicyPackage.from_dict(json.loads(package_path.read_text(encoding="utf-8")))

    def entry_age(
        self,
        key: CacheKey,
        *,
        namespace: Optional[str] = None,
        revision: Optional[int] = None,
        now: Optional[float] = None,
        max_age: Optional[float] = None,
    ) -> Optional[CacheEntryAge]:
        """Age of a stored revision at ``now``, with the optional ``max_age`` bound.

        Read-only: nothing is written and no field is stored.  Returns
        ``None`` when there is no such entry (no ``meta.json`` for the
        selected revision).  A revision whose ``meta.json`` carries no
        numeric ``created_at`` has ``age_s=None``, ``stale=None`` and
        ``reason="unknown_age"`` — undecidable, not fresh (R7).
        """
        namespace = namespace or self.default_namespace
        entry_dir = self._entry_dir(key, namespace)
        latest = self.latest_revision(key, namespace=namespace)
        if latest is None:
            return None
        wanted = latest if revision is None else int(revision)
        if wanted == latest:
            meta = self._read_meta(entry_dir)
        else:
            meta = self._read_meta(entry_dir / self.REVISIONS_DIR / str(wanted))
        if meta is None:
            return None
        created_at = meta.get("created_at")
        if not isinstance(created_at, (int, float)) or isinstance(created_at, bool):
            return CacheEntryAge(
                revision=wanted,
                created_at=None,
                age_s=None,
                max_age=None if max_age is None else float(max_age),
                stale=None,
                reason="unknown_age",
            )
        clock = time.time() if now is None else float(now)
        age_s = clock - float(created_at)
        if max_age is None:
            return CacheEntryAge(
                revision=wanted,
                created_at=float(created_at),
                age_s=age_s,
                max_age=None,
                stale=False,
                reason="no_max_age",
            )
        stale = age_s > float(max_age)
        return CacheEntryAge(
            revision=wanted,
            created_at=float(created_at),
            age_s=age_s,
            max_age=float(max_age),
            stale=stale,
            reason="max_age_exceeded" if stale else "fresh",
        )

    def is_stale(
        self,
        key: CacheKey,
        *,
        namespace: Optional[str] = None,
        revision: Optional[int] = None,
        now: Optional[float] = None,
        max_age: Optional[float] = None,
    ) -> Optional[bool]:
        """The read-path staleness predicate (DEP-070).

        ``True`` when the selected revision is older than ``max_age`` seconds
        at ``now``; ``False`` when fresh or when no ``max_age`` bound was
        given; ``None`` when undecidable (no such entry, or no readable
        ``created_at``).
        """
        report = self.entry_age(
            key,
            namespace=namespace,
            revision=revision,
            now=now,
            max_age=max_age,
        )
        return None if report is None else report.stale

    def latest_revision(self, key: CacheKey, *, namespace: Optional[str] = None) -> Optional[int]:
        """Return the current revision number of an entry, or ``None``."""
        namespace = namespace or self.default_namespace
        entry_dir = self._entry_dir(key, namespace)
        if not (entry_dir / self.PACKAGE_FILE).exists():
            return None
        meta = self._read_meta(entry_dir) or {}
        return int(meta.get("revision", 1) or 1)

    def revisions(self, key: CacheKey, *, namespace: Optional[str] = None) -> list[int]:
        """Every readable revision number for a key, oldest first."""
        namespace = namespace or self.default_namespace
        entry_dir = self._entry_dir(key, namespace)
        latest = self.latest_revision(key, namespace=namespace)
        if latest is None:
            return []
        numbers = {latest}
        revs_dir = entry_dir / self.REVISIONS_DIR
        if revs_dir.exists():
            for child in revs_dir.iterdir():
                if child.is_dir() and child.name.isdigit() and (child / self.PACKAGE_FILE).exists():
                    numbers.add(int(child.name))
        return sorted(numbers)

    def history(self, key: CacheKey, *, namespace: Optional[str] = None) -> list[dict[str, Any]]:
        """The append-only put log for a key (oldest first)."""
        namespace = namespace or self.default_namespace
        path = self._entry_dir(key, namespace) / self.HISTORY_FILE
        if not path.exists():
            return []
        records: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                self._logger.warning("cache_history_corrupt_line", extra={"entry": str(path)})
        return records

    def exists(self, key: CacheKey, *, namespace: Optional[str] = None) -> bool:
        """Check whether an exact-match entry exists."""
        namespace = namespace or self.default_namespace
        return (self._entry_dir(key, namespace) / self.PACKAGE_FILE).exists()

    def list_keys(self, namespace: Optional[str] = None) -> list[CacheKey]:
        """Return all cache keys stored in a namespace."""
        namespace = namespace or self.default_namespace
        keys: list[CacheKey] = []
        ns_dir = self.root / namespace
        if not ns_dir.exists():
            return keys
        for entry_dir in ns_dir.iterdir():
            meta_path = entry_dir / self.META_FILE
            if not meta_path.exists():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                keys.append(CacheKey.from_dict(meta["key"]))
            except (json.JSONDecodeError, KeyError):
                self._logger.warning("cache_corrupt_entry", extra={"entry": str(entry_dir)})
        return keys

    def find_near_matches(
        self,
        key: CacheKey,
        topology_vector: torch.Tensor,
        *,
        epsilon: float = 0.1,
        namespace: Optional[str] = None,
    ) -> list[tuple[float, CertifiedPolicyPackage]]:
        """Near-match search by topology vector L2 distance.

        Returns a list of ``(distance, package)`` tuples sorted by distance,
        including only entries where ``distance <= epsilon``.

        Parameters
        ----------
        key:
            Supplies ``task_type`` and ``vla_version`` filters.  Only entries
            with matching task type and VLA version are considered.
        topology_vector:
            32-D topology feature vector (from ``MorphologyAnalyzer``).
        epsilon:
            Maximum L2 distance for a match.
        namespace:
            Cache namespace to search.
        """
        namespace = namespace or self.default_namespace
        torch = _torch()
        query = torch.as_tensor(topology_vector, dtype=torch.float32).flatten()
        matches: list[tuple[float, CertifiedPolicyPackage]] = []
        ns_dir = self.root / namespace
        if not ns_dir.exists():
            return matches

        for entry_dir in ns_dir.iterdir():
            meta_path = entry_dir / self.META_FILE
            pkg_path = entry_dir / self.PACKAGE_FILE
            if not meta_path.exists() or not pkg_path.exists():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                # Only match same task_type / vla_version for near-match
                meta_key = meta["key"]
                if (
                    meta_key["task_type"] != key.task_type
                    or meta_key["vla_version"] != key.vla_version
                ):
                    continue

                tv_list = meta.get("topology_vector")
                if tv_list is None:
                    continue
                entry_vec = torch.tensor(tv_list, dtype=torch.float32)
                if entry_vec.shape != query.shape:
                    continue
                distance = float(torch.norm(query - entry_vec))
                if distance <= epsilon:
                    pkg = CertifiedPolicyPackage.from_dict(
                        json.loads(pkg_path.read_text(encoding="utf-8"))
                    )
                    matches.append((distance, pkg))
            except (json.JSONDecodeError, KeyError):
                self._logger.warning("cache_corrupt_entry", extra={"entry": str(entry_dir)})

        matches.sort(key=lambda x: x[0])
        return matches

    def clear(self, namespace: Optional[str] = None) -> int:
        """Remove all entries from a namespace.  Returns number removed."""
        namespace = namespace or self.default_namespace
        ns_dir = self.root / namespace
        if not ns_dir.exists():
            return 0
        removed = 0
        for entry_dir in ns_dir.iterdir():
            if entry_dir.is_dir():
                self._rm_tree(entry_dir)
                removed += 1
        return removed

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _ensure_namespace(self, namespace: str) -> None:
        (self.root / namespace).mkdir(parents=True, exist_ok=True)

    def _entry_dir(self, key: CacheKey, namespace: str) -> Path:
        return self.root / namespace / key.sha256()

    def _read_meta(self, entry_dir: Path) -> Optional[dict[str, Any]]:
        meta_path = entry_dir / self.META_FILE
        if not meta_path.exists():
            return None
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            self._logger.warning("cache_corrupt_entry", extra={"entry": str(entry_dir)})
            return None

    def _archive_revision(self, entry_dir: Path, revision: int) -> Path:
        """Copy the live ``meta.json``/``package.json`` to ``revisions/<n>/``."""
        rev_dir = entry_dir / self.REVISIONS_DIR / str(revision)
        rev_dir.mkdir(parents=True, exist_ok=True)
        for name in (self.META_FILE, self.PACKAGE_FILE):
            source = entry_dir / name
            if source.exists():
                shutil.copy2(source, rev_dir / name)
        return rev_dir

    def _append_history(self, entry_dir: Path, record: dict[str, Any]) -> None:
        with (entry_dir / self.HISTORY_FILE).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    @staticmethod
    def _tensor_to_list(tensor: torch.Tensor) -> list[float]:
        return _torch().as_tensor(tensor).flatten().tolist()

    @staticmethod
    def _rm_tree(path: Path) -> None:
        for child in path.iterdir():
            if child.is_dir():
                CalibrationCache._rm_tree(child)
            else:
                child.unlink()
        path.rmdir()
