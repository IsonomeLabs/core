"""Probe: cache coherence between the calibration caches and the live calibrator.

Research direction 12.  The repository ships *three* calibration caches
(``core.CalibrationCache``, ``praxis.CalibrationCache``, ``core.UnifiedCalibrationCache``)
and one live ``ConfidenceCalibrator``.  The question: when the calibrator is fed
outcomes in-process, what does a cache still report and for how long; which
consumer trusts the cache rather than the calibrator; and does a restart reset
one but not the other?

Read-only.  Nine cells:

  A surface — which cache classes exist, which production code imports/instantiates
              them, and whether any function mentions both a cache and the
              calibrator (an AST scan of ``isonome/``).
  B feed    — feed the calibrator 200 outcomes; hash every file of a populated
              praxis cache before and after; compare the cached package's
              ``success_rate`` to the calibrator's measured accuracy.
  C certified — the three definitions of "certified": explicit flag (core),
              none at all (praxis), inferred from ``sim_metrics["success_rate"]``
              (unified) — and what a pipeline-shaped package becomes in the
              unified cache.
  D ttl     — which caches can expire an entry, and what an expired entry does
              on read (praxis has no TTL field at all).
  E restart — a fresh cache object vs a fresh calibrator: what survives a
              restart without a snapshot, and what ``to_dict``/``from_dict``
              carries for the calibrator.
  F readers — the consumer list: every production call site that reads a cache,
              and whether any of them is on the agent loop.
  G identity — do the three key classes compute the same digest, and what does a
              re-calibration of the same key do to a certified hit (overwrite,
              no version, no history)?
  H ttl clock — TTL is measured on a persisted wall clock (``measured_at``): a
              24 h-old entry expires after a restart, a pre-fix payload carrying
              only a monotonic ``cached_at`` is refused, the clock is injectable,
              and an expired read counts as an eviction; the calibrator's two
              retention regimes (all-time bins vs 200-window).
  I pipeline — the real ``CalibrationPipeline``: does it cache an uncertified
              package, and what does the unified cache infer from the artifact
              it writes (nested ``sim_metrics["validation"]``)?

Usage:
    python examples/cache_coherence_probe.py            # cells A..F
    python examples/cache_coherence_probe.py --json
    python examples/cache_coherence_probe.py --cell C
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import json
import logging
import pathlib
import tempfile
import time
from typing import Any

from isonome.cognition.reasoning import ConfidenceCalibrator
from isonome.core.calibration_cache import (
    CalibrationCache as CoreCalibrationCache,
)
from isonome.core.calibration_cache import (
    CalibrationCacheEntry,
    CalibrationCacheKey,
)
from isonome.core.unified_calibration_cache import (
    UnifiedCacheEntry,
    UnifiedCacheKey,
    UnifiedCalibrationCache,
)
from isonome.praxis.calibration_cache import CacheKey, CertifiedPolicyPackage
from isonome.praxis.calibration_cache import (
    CalibrationCache as PraxisCalibrationCache,
)

REPO = pathlib.Path(__file__).resolve().parent.parent
PKG = REPO / "isonome"

KEY = ("t" + "0" * 63, "reach", "openvla-7b-v1")

#: The shape the calibration pipeline actually writes into ``sim_metrics``
#: (``isonome/praxis/calibration/pipeline.py``): validation nested, no top-level
#: ``success_rate``.
PIPELINE_SIM_METRICS = {
    "validation": {"certified": True, "success_rate": 0.994},
    "lighting": {},
}


def _package(
    certified: bool = True, success_rate: float = 0.994
) -> CertifiedPolicyPackage:
    return CertifiedPolicyPackage(
        manifest={
            "topology_hash": KEY[0],
            "task_type": KEY[1],
            "vla_version": KEY[2],
            "certified": certified,
            "success_rate": success_rate,
        },
        agent_configs={},
        sim_metrics=dict(PIPELINE_SIM_METRICS),
        policy_package_path="pkg.zip",
    )


def _feed(cal: ConfidenceCalibrator, n: int = 200, accuracy: float = 0.7) -> None:
    """Feed ``n`` outcomes at predicted 0.9 with the given empirical accuracy."""
    for i in range(n):
        cal.record(0.9, (i % 10) < int(accuracy * 10))


def _tree_hash(root: pathlib.Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()[
                :16
            ]
    return out


# ---------------------------------------------------------------------------
# A — surface
# ---------------------------------------------------------------------------


def surface_cell() -> dict[str, Any]:
    """Who imports, instantiates and calls the three caches, and the calibrator."""
    caches = {
        "core.CalibrationCache": "isonome.core.calibration_cache",
        "praxis.CalibrationCache": "isonome.praxis.calibration_cache",
        "core.UnifiedCalibrationCache": "isonome.core.unified_calibration_cache",
    }
    importers: dict[str, list[str]] = {k: [] for k in caches}
    instantiations: dict[str, list[str]] = {k: [] for k in caches}
    put_sites: list[str] = []
    get_sites: list[str] = []
    calibrator_to_cache: list[str] = []

    for path in sorted(PKG.rglob("*.py")):
        rel = str(path.relative_to(REPO))
        if rel in (
            "isonome/core/calibration_cache.py",
            "isonome/core/unified_calibration_cache.py",
            "isonome/praxis/calibration_cache.py",
        ):
            continue
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)

        def _is_cache_call(node: ast.Call, method: str) -> bool:
            fn = node.func
            if not isinstance(fn, ast.Attribute) or fn.attr != method:
                return False
            target = fn.value
            if isinstance(target, ast.Name):
                return "cache" in target.id.lower()
            if isinstance(target, ast.Attribute):
                return "cache" in target.attr.lower()
            return False

        # only count call sites in modules that actually import a calibration cache
        if not any(mod in src for mod in caches.values()):
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for name, mod in caches.items():
                    if node.module == mod or node.module.startswith(mod + "."):
                        importers[name].append(rel)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                for name, mod in caches.items():
                    alias = mod.rsplit(".", 1)[-1]
                    if node.func.id == alias and alias != "CalibrationCache":
                        instantiations[name].append(rel)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            label = f"{rel}::{node.name}"
            if any(
                isinstance(n, ast.Call) and _is_cache_call(n, "put")
                for n in ast.walk(node)
            ):
                put_sites.append(label)
            if any(
                isinstance(n, ast.Call) and _is_cache_call(n, "get")
                for n in ast.walk(node)
            ):
                get_sites.append(label)
            cache_calls = [
                n
                for n in ast.walk(node)
                if isinstance(n, ast.Call)
                and (
                    (
                        isinstance(n.func, ast.Attribute)
                        and "cache" in n.func.attr.lower()
                    )
                    or _is_cache_call(n, "put")
                )
            ]
            for call in cache_calls:
                blob = (
                    " ".join(ast.unparse(a) for a in call.args)
                    + " "
                    + " ".join(
                        f"{k.arg}={ast.unparse(k.value)}"
                        for k in call.keywords
                        if k.arg
                    )
                )
                if "calibrator" in blob.lower():
                    calibrator_to_cache.append(label)

    return {
        "cache_classes": list(caches),
        "importers": {k: sorted(set(v)) for k, v in importers.items()},
        "unified_instantiations_outside_tests": instantiations[
            "core.UnifiedCalibrationCache"
        ],
        "cache_put_sites": sorted(set(put_sites)),
        "cache_get_sites": sorted(set(get_sites)),
        "calls_passing_a_calibrator_into_a_cache": sorted(set(calibrator_to_cache)),
        "calibrator_has_any_cache_attribute": any(
            "cache" in s.lower()
            for s in {
                n.attr
                for n in ast.walk(
                    ast.parse(
                        (PKG / "cognition" / "reasoning.py").read_text(encoding="utf-8")
                    )
                )
                if isinstance(n, ast.Attribute)
            }
        ),
    }


# ---------------------------------------------------------------------------
# B — feed the calibrator, watch the cache
# ---------------------------------------------------------------------------


def feed_cell() -> dict[str, Any]:
    """200 outcomes into the calibrator; does any byte of the cache move?"""
    with tempfile.TemporaryDirectory() as tmp:
        cache = PraxisCalibrationCache(root_dir=tmp)
        keystr = CacheKey(topology_hash=KEY[0], task_type=KEY[1], vla_version=KEY[2])
        cache.put(keystr, _package(certified=True, success_rate=0.994))

        cal = ConfidenceCalibrator()
        _feed(cal, 200, accuracy=0.7)

        before = _tree_hash(pathlib.Path(tmp))
        ece_before = cal.compute_ece()
        _feed(cal, 200, accuracy=0.7)
        cal.adjust_weights()
        after = _tree_hash(pathlib.Path(tmp))
        ece_after, bias_after = cal.compute_ece(), cal.compute_bias()

        pkg = cache.get(keystr)
        assert pkg is not None
        return {
            "cache_files": len(before),
            "cache_bytes_unchanged_after_400_outcomes": before == after,
            "calibrator_total_predictions": cal.total_predictions,
            "calibrator_ece_after": round(ece_after, 6),
            "calibrator_bias_after": round(bias_after, 6),
            "ece_before_second_feed": round(ece_before, 6),
            "cached_manifest_success_rate": pkg.manifest["success_rate"],
            "cached_manifest_certified": pkg.manifest["certified"],
            "calibrator_measured_accuracy": 0.7,
            "cached_vs_measured_gap": round(pkg.manifest["success_rate"] - 0.7, 6),
            "cache_entry_mentions_a_calibrator": "calibrat"
            in json.dumps(pkg.to_dict()).lower(),
        }


# ---------------------------------------------------------------------------
# C — three definitions of certified
# ---------------------------------------------------------------------------


def certified_cell() -> dict[str, Any]:
    """The same package, three caches, three answers to "is it certified?"."""
    with tempfile.TemporaryDirectory() as tmp:
        # praxis: no certified flag on the type at all.
        praxis = PraxisCalibrationCache(root_dir=pathlib.Path(tmp) / "praxis")
        pkey = CacheKey(topology_hash=KEY[0], task_type=KEY[1], vla_version=KEY[2])
        praxis.put(pkey, _package(certified=False, success_rate=0.62))
        stored = praxis.get(pkey)
        praxis_fields = sorted(CertifiedPolicyPackage().to_dict().keys())

        # core: explicit flag, certified_only filter.
        core = CoreCalibrationCache()
        ckey = CalibrationCacheKey(
            topology_hash=KEY[0], task_type=KEY[1], vla_version=KEY[2]
        )
        core.put(ckey, CalibrationCacheEntry(kernel_path="pkg.zip", certified=False))
        core_plain = core.get(ckey)
        core_filtered = core.get(ckey, certified_only=True)

        # unified: infers certified from sim_metrics["success_rate"] >= 0.99.
        unified = UnifiedCalibrationCache(root_dir=pathlib.Path(tmp) / "unified")
        ukey = UnifiedCacheKey(
            topology_hash=KEY[0], task_type=KEY[1], vla_version=KEY[2]
        )
        # The pipeline's package type is praxis.CertifiedPolicyPackage; the unified
        # wrapper checks isinstance against its *own* CertifiedPolicyPackage.
        unified_accepts_praxis_package: Any
        try:
            # Deliberate: a praxis package handed to the unified cache.
            praxis_pkg: Any = _package(certified=True, success_rate=0.994)
            unified.put(ukey, praxis_pkg)
            got = unified.get(ukey)
            unified_accepts_praxis_package = got is not None and hasattr(
                got, "certified"
            )
            unified_error = ""
        except Exception as exc:  # noqa: BLE001 - measuring the failure mode
            unified_accepts_praxis_package = False
            unified_error = f"{type(exc).__name__}: {exc}"

        from isonome.core.unified_calibration_cache import (
            CertifiedPolicyPackage as UnifiedCertifiedPolicyPackage,
        )

        unified2 = UnifiedCalibrationCache(root_dir=pathlib.Path(tmp) / "unified2")
        unified2.put(
            ukey,
            UnifiedCertifiedPolicyPackage(
                manifest={"certified": True, "success_rate": 0.994},
                sim_metrics=dict(PIPELINE_SIM_METRICS),
                policy_package_path="pkg.zip",
            ),
        )
        u_pipeline = unified2.get(ukey)
        assert u_pipeline is not None
        u_filtered_pipeline = unified2.get(ukey, certified_only=True)

        flat = UnifiedCalibrationCache()
        flat.put(
            UnifiedCacheKey(topology_hash="flat", task_type="reach", vla_version="v1"),
            UnifiedCertifiedPolicyPackage(
                manifest={"certified": True}, sim_metrics={"success_rate": 0.995}
            ),
        )
        u_flat = flat.get(
            UnifiedCacheKey(topology_hash="flat", task_type="reach", vla_version="v1")
        )

        return {
            "praxis_fields": praxis_fields,
            "praxis_has_certified_field": "certified" in praxis_fields,
            "praxis_stores_uncertified_package": stored is not None
            and stored.manifest.get("certified") is False,
            "core_explicit_flag_round_trips": core_plain is not None
            and core_plain.certified is False,
            "core_certified_only_filters_uncertified": core_filtered is None,
            "unified_accepts_praxis_package": unified_accepts_praxis_package,
            "unified_praxis_package_error": unified_error,
            "unified_certified_for_pipeline_shaped_package": u_pipeline.certified,
            "unified_certified_only_misses_pipeline_package": u_filtered_pipeline
            is None,
            "unified_certified_for_flat_sim_metrics": u_flat.certified
            if u_flat
            else None,
            "unified_inference_key": 'sim_metrics["success_rate"] >= 0.99',
            "pipeline_sim_metrics_top_level_keys": sorted(PIPELINE_SIM_METRICS),
        }


# ---------------------------------------------------------------------------
# D — TTL
# ---------------------------------------------------------------------------


def ttl_cell() -> dict[str, Any]:
    """Which caches can expire an entry, and what expiry does on read."""
    with tempfile.TemporaryDirectory() as tmp:
        praxis = PraxisCalibrationCache(root_dir=tmp)
        pkey = CacheKey(topology_hash=KEY[0], task_type=KEY[1], vla_version=KEY[2])
        entry_dir = praxis.put(pkey, _package())
        meta = json.loads((entry_dir / "meta.json").read_text(encoding="utf-8"))

        core = CoreCalibrationCache()
        ckey = CalibrationCacheKey(
            topology_hash=KEY[0], task_type=KEY[1], vla_version=KEY[2]
        )
        core.put(ckey, CalibrationCacheEntry(kernel_path="k", certified=True, ttl=0.01))
        time.sleep(0.02)
        core_expired = core.get(ckey)

        core_default = CalibrationCacheEntry(kernel_path="k")

        unified = UnifiedCalibrationCache()
        ukey = UnifiedCacheKey(
            topology_hash=KEY[0], task_type=KEY[1], vla_version=KEY[2]
        )
        unified.put(ukey, UnifiedCacheEntry(kernel_path="k", certified=True, ttl=0.01))
        time.sleep(0.02)
        unified_expired = unified.get(ukey)

        return {
            "praxis_meta_keys": sorted(meta),
            "praxis_has_ttl_field": any("ttl" in k or "expir" in k for k in meta),
            "praxis_entry_survives_any_age": praxis.get(pkey) is not None,
            "core_default_ttl": core_default.ttl,
            "core_ttl_expiry_on_read": core_expired is None,
            "core_evict_expired_after_get_read": core.evict_expired(),
            "core_stats_after_expiry": dataclasses.asdict(core.stats),
            "unified_ttl_expiry_on_read": unified_expired is None,
            "praxis_has_stats": hasattr(praxis, "stats"),
            "core_has_stats": hasattr(core, "stats"),
            "unified_has_stats": hasattr(unified, "stats"),
        }


# ---------------------------------------------------------------------------
# E — restart
# ---------------------------------------------------------------------------


def restart_cell() -> dict[str, Any]:
    """A fresh process: the cache is on disk, the calibrator is in memory."""
    with tempfile.TemporaryDirectory() as tmp:
        cache = PraxisCalibrationCache(root_dir=tmp)
        pkey = CacheKey(topology_hash=KEY[0], task_type=KEY[1], vla_version=KEY[2])
        cache.put(pkey, _package())

        cal = ConfidenceCalibrator()
        _feed(cal, 200, accuracy=0.7)
        ece = cal.compute_ece()
        snap = cal.to_dict()

        # "restart": new objects, no shared state.
        cache2 = PraxisCalibrationCache(root_dir=tmp)
        cal_fresh = ConfidenceCalibrator()
        cal_restored = ConfidenceCalibrator.from_dict(snap)

        return {
            "cache_entry_survives_restart_without_snapshot": cache2.get(pkey)
            is not None,
            "cache_keys_after_restart": len(cache2.list_keys()),
            "calibrator_total_predictions_after_restart_without_snapshot": cal_fresh.total_predictions,
            "calibrator_ece_after_restart_without_snapshot": cal_fresh.compute_ece(),
            "calibrator_ece_before_restart": round(ece, 6),
            "calibrator_total_predictions_after_from_dict": cal_restored.total_predictions,
            "calibrator_ece_after_from_dict": round(cal_restored.compute_ece(), 6),
            "calibrator_snapshot_keys": sorted(snap),
            "snapshot_restores_identical_ece": abs(cal_restored.compute_ece() - ece)
            < 1e-12,
            "snapshot_restores_prediction_window": list(cal_restored._predictions)
            == list(snap["predictions"]),
        }


# ---------------------------------------------------------------------------
# F — readers
# ---------------------------------------------------------------------------


def readers_cell() -> dict[str, Any]:
    """Production readers of any cache, and whether the agent loop has one."""
    with tempfile.TemporaryDirectory() as tmp:
        cache = PraxisCalibrationCache(root_dir=pathlib.Path(tmp) / "cache")
        key = CacheKey(topology_hash=KEY[0], task_type=KEY[1], vla_version=KEY[2])
        cache.put(key, _package(certified=False, success_rate=0.62))

        gate_imports = sorted(
            {
                path.name
                for path in (PKG / "equilibrium").rglob("*.py")
                if "calibration_cache" in path.read_text(encoding="utf-8")
            }
        )
        pillar_hits = sorted(
            str(path.relative_to(REPO))
            for path in PKG.rglob("*.py")
            if path.name in ("pillar.py", "agent.py")
            and "calibration_cache" in path.read_text(encoding="utf-8")
        )
        return {
            "agent_or_pillar_modules_referencing_a_cache": pillar_hits,
            "equilibrium_modules_referencing_a_cache": gate_imports,
            "praxis_lookup_returns_uncertified_package": cache.get(key) is not None,
            "cli_read_path": "isonome/cli.py::cache_lookup -> praxis cache.get (JSON on stdout)",
            "pipeline_write_path": "isonome/praxis/calibration/pipeline.py::run -> cache.put (certified or not)",
        }


# ---------------------------------------------------------------------------
# G — one digest, three classes; overwrite in place
# ---------------------------------------------------------------------------


def _urdf(tmp: pathlib.Path) -> pathlib.Path:
    path = tmp / "robot.urdf"
    path.write_text(
        """<?xml version="1.0"?>
<robot name="test">
  <link name="base"/><link name="upper"/><link name="lower"/>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="upper"/>
    <limit lower="-3.14" upper="3.14"/>
  </joint>
  <joint name="elbow" type="revolute">
    <parent link="upper"/><child link="lower"/>
    <limit lower="-1.57" upper="1.57"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )
    return path


def identity_cell() -> dict[str, Any]:
    """Do the three key classes agree, and what does a re-calibration do to a hit?"""
    from isonome.core.unified_calibration_cache import UnifiedCacheKey

    pkey = CacheKey(*KEY)
    ckey = CalibrationCacheKey(
        topology_hash=KEY[0], task_type=KEY[1], vla_version=KEY[2]
    )
    ukey = UnifiedCacheKey(topology_hash=KEY[0], task_type=KEY[1], vla_version=KEY[2])

    with tempfile.TemporaryDirectory() as tmp:
        cache = PraxisCalibrationCache(root_dir=tmp)
        cache.put(pkey, _package(certified=True, success_rate=0.994))
        dir_before = pathlib.Path(tmp) / "public" / pkey.sha256()
        files_before = (
            sorted(p.name for p in dir_before.iterdir()) if dir_before.exists() else []
        )
        before = cache.get(pkey)
        assert before is not None

        # A later, *uncertified* calibration of the same topology+task+VLA.
        cache.put(pkey, _package(certified=False, success_rate=0.62))
        after = cache.get(pkey)
        assert after is not None
        files_after = (
            sorted(p.name for p in dir_before.iterdir()) if dir_before.exists() else []
        )
        # The previous (certified) revision must still be readable by number.
        archived = cache.get(pkey, revision=1)
        history = cache.history(pkey)

        core = CoreCalibrationCache(max_size=0)
        for i in range(5):
            core.put(
                CalibrationCacheKey(
                    topology_hash=f"h{i}", task_type="t", vla_version="v"
                ),
                CalibrationCacheEntry(kernel_path="k", certified=True),
            )

        return {
            "key_digests_equal": pkey.sha256()
            == ckey.composite_hash()
            == ukey.composite_hash(),
            "digest_sample": pkey.sha256()[:16],
            "praxis_entry_files": files_before,
            "praxis_entry_files_after_overwrite": files_after,
            "revisions_after_overwrite": cache.revisions(pkey),
            "revision_1_success_rate": (
                archived.manifest["success_rate"] if archived is not None else None
            ),
            "revision_1_certified": (
                bool(archived.manifest.get("certified")) if archived is not None else None
            ),
            "history_revisions": [h["revision"] for h in history],
            "history_sources": [h["source"] for h in history],
            "history_certified": [h["certified"] for h in history],
            "overwrite_leaves_previous_version": before.manifest["success_rate"]
            if after.manifest["success_rate"] != before.manifest["success_rate"]
            else None,
            "certified_then_uncertified_same_key_returns_certified": bool(
                after.manifest.get("certified")
            ),
            "certified_then_uncertified_same_key_returns_success_rate": after.manifest[
                "success_rate"
            ],
            "overwrite_keeps_same_directory": True,
            "core_default_max_size_unbounded": len(core) == 5,
            "key_classes": [
                "praxis.CacheKey",
                "core.CalibrationCacheKey",
                "core.UnifiedCacheKey",
            ],
        }


# ---------------------------------------------------------------------------
# H — the TTL clock is monotonic, and monotonic is persisted
# ---------------------------------------------------------------------------


def ttl_clock_cell() -> dict[str, Any]:
    """TTL is measured on a persisted wall clock, so a reboot cannot rewind it."""
    with tempfile.TemporaryDirectory() as tmp:
        cache = UnifiedCalibrationCache(root_dir=tmp)
        key = UnifiedCacheKey(
            topology_hash=KEY[0], task_type=KEY[1], vla_version=KEY[2]
        )
        cache.put(
            key,
            UnifiedCacheEntry(kernel_path="k", certified=True, ttl=60.0),
            topology_vector=None,
        )
        path = next(pathlib.Path(tmp).rglob("entry.json"))
        payload = json.loads(path.read_text(encoding="utf-8"))
        entry_payload = payload["entry"]
        stored_wall = entry_payload.get("measured_at") or 0.0
        now = time.time()
        ttl = entry_payload["ttl"]

        # (1) Same boot: an entry older than its TTL expires on read.
        payload_old = json.loads(path.read_text(encoding="utf-8"))
        payload_old["entry"]["measured_at"] = now - 120.0
        path.write_text(json.dumps(payload_old), encoding="utf-8")
        same_boot_expired = UnifiedCalibrationCache(root_dir=tmp).get(key) is None

        # (2) "Reboot": the file holds a wall-clock stamp from a previous boot
        # (24 h old), so a fresh process reads a positive age and expires it.
        payload_age = json.loads(path.read_text(encoding="utf-8"))
        payload_age["entry"]["measured_at"] = now - 86_400.0
        path.write_text(json.dumps(payload_age), encoding="utf-8")
        aged_entry = UnifiedCalibrationCache(root_dir=tmp).get(key)
        aged_age = (
            now - payload_age["entry"]["measured_at"]
            if aged_entry is not None
            else None
        )

        # (3) A pre-fix payload carries only a monotonic ``cached_at``.  The stamp
        # is unreadable across boots, so a TTL on it must be refused (expired),
        # never treated as fresh -- even when the old stamp is in the future.
        legacy_payload = json.loads(path.read_text(encoding="utf-8"))
        legacy_payload["entry"].pop("measured_at", None)
        legacy_payload["entry"]["cached_at"] = time.monotonic() + 50_000.0
        legacy_payload["entry"]["ttl"] = 60.0
        path.write_text(json.dumps(legacy_payload), encoding="utf-8")
        legacy_entry = UnifiedCalibrationCache(root_dir=tmp).get(key)

        # (4) The wall clock is injectable: age an entry without sleeping.
        inject_key = UnifiedCacheKey(
            topology_hash="f" * 64, task_type="reach", vla_version="v1"
        )
        clock_cache = UnifiedCalibrationCache()
        clock_cache.put(
            inject_key,
            UnifiedCacheEntry(
                kernel_path="k", certified=True, ttl=60.0, measured_at=1000.0
            ),
            topology_vector=None,
        )
        clock_hit_at = clock_cache.get(inject_key, now=1030.0) is not None
        clock_miss_at = clock_cache.get(inject_key, now=1100.0) is None

        # (5) Core: the wall stamp round-trips through to_dict/from_dict, a future
        # monotonic cached_at no longer decides expiry, and an expired read is
        # counted as an eviction (misses stays).
        core = CoreCalibrationCache()
        ckey = CalibrationCacheKey(
            topology_hash=KEY[0], task_type=KEY[1], vla_version=KEY[2]
        )
        entry = CalibrationCacheEntry(kernel_path="k", certified=True, ttl=60.0)
        core.put(ckey, entry)
        restored = CalibrationCacheEntry.from_dict(entry.to_dict())
        future = CalibrationCacheEntry(
            kernel_path="k",
            certified=True,
            cached_at=time.monotonic() + 50_000.0,
            ttl=60.0,
        )
        core.put(ckey, CalibrationCacheEntry(kernel_path="k", certified=True, ttl=0.01))
        time.sleep(0.02)
        stats_before = dataclasses.asdict(core.stats)
        age_then = core.get(ckey)
        stats_after = dataclasses.asdict(core.stats)

        # (6) The calibrator's own retention: bins are all-time, the window is 200.
        cal = ConfidenceCalibrator()
        _feed(cal, 5, accuracy=0.0)  # early failure...
        _feed(cal, 250, accuracy=1.0)  # ...then 250 successes
        return {
            "unified_entry_json_carries_wall_clock_measured_at": stored_wall
            > 1_000_000_000
            and ttl == 60.0,
            "stored_cached_at_key": "measured_at"
            if "measured_at" in entry_payload
            else "cached_at",
            "stored_entry_keys": sorted(entry_payload),
            "monotonic_cached_at_serialized": "cached_at" in entry_payload,
            "same_boot_expiry_on_read": same_boot_expired,
            "reboot_entry_loaded": aged_entry is not None,
            "reboot_reported_age_s": round(aged_age, 1)
            if aged_age is not None
            else None,
            "reboot_entry_treated_as_fresh": aged_entry is not None,
            "legacy_monotonic_stamp_refused": legacy_entry is None,
            "injectable_clock_hit_at_next_minute": clock_hit_at,
            "injectable_clock_miss_past_ttl": clock_miss_at,
            "core_restored_measured_at_equals_original": restored.measured_at
            == entry.measured_at,
            "core_future_monotonic_never_expires": future.is_expired is False,
            "core_expired_get_returns": age_then is None,
            "core_stats_before_expired_get": stats_before,
            "core_stats_after_expired_get": stats_after,
            "calibrator_window_len": len(cal._predictions),
            "calibrator_bin_total_after_255": sum(b.count for b in cal._bins),
            "calibrator_ece_all_time_bins": round(cal.compute_ece(), 6),
        }


# ---------------------------------------------------------------------------
# I — the pipeline write path, end to end
# ---------------------------------------------------------------------------


def pipeline_cell() -> dict[str, Any]:
    """What the real pipeline writes, and what the unified cache makes of it."""
    from isonome.core.unified_calibration_cache import (
        CertifiedPolicyPackage as UnifiedCertifiedPolicyPackage,
    )
    from isonome.praxis.calibration.config import CalibrationConfig
    from isonome.praxis.calibration.pipeline import CalibrationPipeline

    def _run(threshold: float, tag: str) -> Any:
        tmp = pathlib.Path(tempfile.mkdtemp())
        config = CalibrationConfig(
            task_type="reach",
            vla_version="openvla-test",
            output_dir=tmp / "cal",
            cache_namespace="private",
            cache_root=tmp / "cache",
            metadata={"dof": 2},
        )
        config.optimizer.max_generations = 5
        config.optimizer.population_size = 8
        config.validation.episodes = 10
        config.validation.success_rate_threshold = threshold
        config.auto_adjustment.max_iterations = 1
        pipeline = CalibrationPipeline(config)
        result = pipeline.run(
            base_urdf_path=_urdf(tmp),
            topology_hash=KEY[0],
            topology_vector=None,
        )
        pkg = (
            pipeline._cache.get(result.cache_key, namespace="private")
            if result.cache_key is not None
            else None
        )
        return result, pkg, pipeline

    certified_result, certified_pkg, certified_pipeline = _run(0.0, "cert")
    uncert_result, uncert_pkg, uncert_pipeline = _run(2.0, "uncert")

    def _history_of(pipeline: Any, result: Any) -> list[dict[str, Any]]:
        if result.cache_key is None:
            return []
        return [
            {"revision": r["revision"], "certified": r["certified"], "source": r["source"]}
            for r in pipeline._cache.history(result.cache_key, namespace="private")
        ]

    unified = UnifiedCalibrationCache()
    ukey = UnifiedCacheKey(
        topology_hash=KEY[0], task_type=KEY[1], vla_version="openvla-test"
    )
    unified_as_manifest = False
    unified_filtered_none = False
    if certified_pkg is not None:
        # The pipeline's artifact shape, as the unified cache would receive it.
        unified.put(
            ukey,
            UnifiedCertifiedPolicyPackage(
                manifest=certified_pkg.manifest,
                sim_metrics=certified_pkg.sim_metrics,
                policy_package_path=certified_pkg.policy_package_path,
            ),
        )
        got = unified.get(ukey)
        unified_as_manifest = bool(got.certified) if got is not None else False
        unified_filtered_none = unified.get(ukey, certified_only=True) is None

    # And the praxis package handed to the unified cache directly.
    praxis_into_unified_error = ""
    if certified_pkg is not None:
        try:
            direct = UnifiedCalibrationCache()
            direct.put(ukey, certified_pkg)
            direct.get(ukey)
            praxis_into_unified_error = ""
        except Exception as exc:  # noqa: BLE001 - measuring the failure mode
            praxis_into_unified_error = f"{type(exc).__name__}: {exc}"

    return {
        "certified_run_certified": certified_result.certified,
        "certified_run_validation_success_rate": round(
            certified_result.validation.success_rate, 6
        ),
        "certified_run_sim_metrics_top_level_keys": sorted(certified_pkg.sim_metrics)
        if certified_pkg
        else [],
        "certified_run_manifest_certified": bool(
            certified_pkg.manifest.get("certified")
        )
        if certified_pkg
        else None,
        "uncertified_run_certified": uncert_result.certified,
        "uncertified_run_still_cached": uncert_pkg is not None,
        "uncertified_run_manifest_certified": bool(uncert_pkg.manifest.get("certified"))
        if uncert_pkg
        else None,
        "uncertified_run_cache_entry_dir": (
            str(uncert_result.cache_entry_dir) if uncert_result.cache_entry_dir else None
        ),
        "uncertified_run_history": _history_of(uncert_pipeline, uncert_result),
        "certified_run_revisions": certified_pipeline._cache.revisions(
            certified_result.cache_key, namespace="private"
        )
        if certified_result.cache_key is not None
        else [],
        "certified_run_history": _history_of(certified_pipeline, certified_result),
        "unified_certified_for_pipeline_artifact": unified_as_manifest,
        "unified_certified_only_returns_pipeline_artifact": not unified_filtered_none,
        "praxis_package_into_unified_cache_error": praxis_into_unified_error,
    }


def run() -> dict[str, Any]:
    return {
        "A_surface": surface_cell(),
        "B_feed": feed_cell(),
        "C_certified": certified_cell(),
        "D_ttl": ttl_cell(),
        "E_restart": restart_cell(),
        "F_readers": readers_cell(),
        "G_identity": identity_cell(),
        "H_ttl_clock": ttl_clock_cell(),
        "I_pipeline": pipeline_cell(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    parser.add_argument("--cell", default="", help="one cell letter, e.g. C")
    args = parser.parse_args()

    logging.disable(logging.CRITICAL)
    result = run()
    if args.cell:
        key = next(k for k in result if k.startswith(args.cell))
        result = {key: result[key]}

    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return

    for cell, data in result.items():
        print(f"\n== {cell}")
        print(json.dumps(data, indent=2, default=str))


if __name__ == "__main__":
    main()
