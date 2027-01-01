"""TTL is measured on a persisted wall clock, not on the boot's monotonic clock.

DEP-059 / iteration-063.  The contract pinned here:

* a written entry serializes ``measured_at`` (epoch) and never serializes
  ``cached_at`` (``time.monotonic`` is per-boot and meaningless on disk);
* expiry is evaluated as ``now - measured_at > ttl`` with an injectable
  ``now`` on ``get``/``has``/``evict_expired`` so an entry can be aged
  without sleeping;
* a pre-fix payload carrying only a monotonic ``cached_at`` is *unreadable*
  and therefore expired whenever a TTL is set -- never fresh;
* removing an expired entry on read is counted in ``stats.evictions``
  (``misses`` keeps its own count).
"""

from __future__ import annotations

import json
import pathlib
import time

import pytest

from isonome.core.calibration_cache import (
    CalibrationCache,
    CalibrationCacheEntry,
    CalibrationCacheKey,
)
from isonome.core.unified_calibration_cache import (
    UnifiedCacheEntry,
    UnifiedCacheKey,
    UnifiedCalibrationCache,
)

KEY = ("a" * 64, "reach", "v1")


def _core_key() -> CalibrationCacheKey:
    return CalibrationCacheKey(
        topology_hash=KEY[0], task_type=KEY[1], vla_version=KEY[2]
    )


def _unified_key(topology_hash: str = KEY[0]) -> UnifiedCacheKey:
    return UnifiedCacheKey(
        topology_hash=topology_hash, task_type=KEY[1], vla_version=KEY[2]
    )


class TestEntryStamps:
    @pytest.mark.parametrize("entry_cls", [CalibrationCacheEntry, UnifiedCacheEntry])
    def test_new_entry_gets_a_wall_clock_stamp(self, entry_cls) -> None:
        before = time.time()
        entry = entry_cls(kernel_path="k")
        assert entry.measured_at is not None
        assert before <= entry.measured_at <= time.time()
        # cached_at is still there for in-process use, and is monotonic.
        assert entry.cached_at < 1_000_000_000

    @pytest.mark.parametrize("entry_cls", [CalibrationCacheEntry, UnifiedCacheEntry])
    def test_to_dict_serializes_measured_at_and_not_cached_at(self, entry_cls) -> None:
        entry = entry_cls(kernel_path="k", certified=True, ttl=60.0)
        d = entry.to_dict()
        assert "measured_at" in d
        assert "cached_at" not in d
        assert d["measured_at"] == entry.measured_at
        assert d["ttl"] == 60.0

    @pytest.mark.parametrize("entry_cls", [CalibrationCacheEntry, UnifiedCacheEntry])
    def test_round_trip_preserves_measured_at(self, entry_cls) -> None:
        entry = entry_cls(kernel_path="k", certified=True, ttl=60.0)
        restored = entry_cls.from_dict(entry.to_dict())
        assert restored.measured_at == entry.measured_at
        assert restored.ttl == 60.0
        assert restored.certified is True

    @pytest.mark.parametrize("entry_cls", [CalibrationCacheEntry, UnifiedCacheEntry])
    def test_ttl_is_evaluated_against_the_wall_clock(self, entry_cls) -> None:
        entry = entry_cls(kernel_path="k", ttl=60.0, measured_at=1_000_000.0)
        assert entry.is_expired_at(1_000_059.0) is False
        assert entry.is_expired_at(1_000_061.0) is True

    @pytest.mark.parametrize("entry_cls", [CalibrationCacheEntry, UnifiedCacheEntry])
    def test_no_ttl_never_expires(self, entry_cls) -> None:
        entry = entry_cls(kernel_path="k", measured_at=0.0)
        assert entry.is_expired_at(10**12) is False

    @pytest.mark.parametrize("entry_cls", [CalibrationCacheEntry, UnifiedCacheEntry])
    def test_a_monotonic_only_stamp_is_refused_when_a_ttl_is_set(
        self, entry_cls
    ) -> None:
        legacy = {
            "kernel_path": "k",
            "metadata": {},
            "certified": True,
            # A previous boot's uptime -- the old code read this as "fresh".
            "cached_at": time.monotonic() + 50_000.0,
            "ttl": 60.0,
        }
        restored = entry_cls.from_dict(legacy)
        assert restored.measured_at is None
        assert restored.is_expired_at(time.time()) is True

    @pytest.mark.parametrize("entry_cls", [CalibrationCacheEntry, UnifiedCacheEntry])
    def test_legacy_payload_without_ttl_still_loads(self, entry_cls) -> None:
        legacy = {
            "kernel_path": "k",
            "metadata": {"episodes": 10},
            "certified": False,
            "cached_at": 5.0,
            "ttl": None,
        }
        restored = entry_cls.from_dict(legacy)
        assert restored.metadata == {"episodes": 10}
        assert restored.is_expired_at(time.time()) is False

    @pytest.mark.parametrize("entry_cls", [CalibrationCacheEntry, UnifiedCacheEntry])
    def test_a_future_monotonic_stamp_cannot_extend_a_ttl(self, entry_cls) -> None:
        entry = entry_cls(
            kernel_path="k",
            ttl=60.0,
            measured_at=1_000.0,
            cached_at=time.monotonic() + 50_000.0,
        )
        assert entry.is_expired_at(1_100.0) is True


class TestCoreCacheClock:
    def test_get_accepts_an_injected_now(self) -> None:
        cache = CalibrationCache()
        key = _core_key()
        cache.put(
            key, CalibrationCacheEntry(kernel_path="k", ttl=60.0, measured_at=1_000.0)
        )
        assert cache.get(key, now=1_030.0) is not None
        assert cache.get(key, now=1_100.0) is None

    def test_expired_get_counts_an_eviction_and_a_miss(self) -> None:
        cache = CalibrationCache()
        key = _core_key()
        cache.put(
            key, CalibrationCacheEntry(kernel_path="k", ttl=60.0, measured_at=1_000.0)
        )
        assert cache.get(key, now=1_100.0) is None
        assert cache.stats.misses == 1
        assert cache.stats.hits == 0
        assert cache.stats.evictions == 1
        assert len(cache) == 0
        # The entry is gone: a second read is a plain miss, not another eviction.
        assert cache.get(key, now=1_100.0) is None
        assert cache.stats.evictions == 1

    def test_expired_get_no_longer_returns_a_stale_evict_count(self) -> None:
        cache = CalibrationCache()
        key = _core_key()
        cache.put(
            key, CalibrationCacheEntry(kernel_path="k", ttl=60.0, measured_at=1_000.0)
        )
        cache.get(key, now=1_100.0)
        assert cache.evict_expired(now=1_100.0) == 0

    def test_has_accepts_an_injected_now_and_counts_the_eviction(self) -> None:
        cache = CalibrationCache()
        key = _core_key()
        cache.put(
            key, CalibrationCacheEntry(kernel_path="k", ttl=60.0, measured_at=1_000.0)
        )
        assert cache.has(key, now=1_030.0) is True
        assert cache.has(key, now=1_100.0) is False
        assert cache.stats.evictions == 1

    def test_evict_expired_accepts_an_injected_now(self) -> None:
        cache = CalibrationCache()
        key = _core_key()
        cache.put(
            key, CalibrationCacheEntry(kernel_path="k", ttl=60.0, measured_at=1_000.0)
        )
        assert cache.evict_expired(now=1_030.0) == 0
        assert cache.evict_expired(now=1_100.0) == 1
        assert cache.stats.evictions == 1

    def test_restored_entry_from_two_ttls_ago_is_expired_after_deserialization(
        self,
    ) -> None:
        """The exit question's round-trip: t0 - 2*ttl through from_dict."""

        def restore() -> CalibrationCache:
            entry = CalibrationCacheEntry(
                kernel_path="k", certified=True, ttl=60.0, measured_at=10_000.0
            )
            # Restored into a fresh cache with no in-process knowledge of the write.
            return CalibrationCache.from_dict(
                {
                    "entries": [
                        {
                            "key": {
                                "topology_hash": KEY[0],
                                "task_type": KEY[1],
                                "vla_version": KEY[2],
                            },
                            "entry": entry.to_dict(),
                        }
                    ]
                }
            )

        key = _core_key()
        assert restore().get(key, now=10_000.0 + 30.0) is not None
        assert restore().get(key, now=10_000.0 + 2 * 60.0) is None

    def test_cache_survives_to_dict_round_trip_with_a_wall_stamp(self) -> None:
        cache = CalibrationCache()
        key = _core_key()
        cache.put(
            key, CalibrationCacheEntry(kernel_path="k", ttl=60.0, measured_at=1_000.0)
        )
        restored = CalibrationCache.from_dict(cache.to_dict())
        assert restored.get(key, now=1_030.0) is not None
        assert restored.get(key, now=1_100.0) is None


class TestUnifiedCacheClock:
    def test_get_accepts_an_injected_now(self) -> None:
        cache = UnifiedCalibrationCache()
        key = _unified_key()
        cache.put(
            key,
            UnifiedCacheEntry(kernel_path="k", ttl=60.0, measured_at=1_000.0),
            topology_vector=None,
        )
        assert cache.get(key, now=1_030.0) is not None
        assert cache.get(key, now=1_100.0) is None

    def test_expired_get_counts_an_eviction(self) -> None:
        cache = UnifiedCalibrationCache()
        key = _unified_key()
        cache.put(
            key,
            UnifiedCacheEntry(kernel_path="k", ttl=60.0, measured_at=1_000.0),
            topology_vector=None,
        )
        assert cache.get(key, now=1_100.0) is None
        assert cache.stats.misses == 1
        assert cache.stats.evictions == 1

    def test_has_accepts_an_injected_now(self) -> None:
        cache = UnifiedCalibrationCache()
        key = _unified_key()
        cache.put(
            key,
            UnifiedCacheEntry(kernel_path="k", ttl=60.0, measured_at=1_000.0),
            topology_vector=None,
        )
        assert cache.has(key, now=1_030.0) is True
        assert cache.has(key, now=1_100.0) is False
        assert cache.stats.evictions == 1

    def test_evict_expired_accepts_an_injected_now(self) -> None:
        cache = UnifiedCalibrationCache()
        key = _unified_key()
        cache.put(
            key,
            UnifiedCacheEntry(kernel_path="k", ttl=60.0, measured_at=1_000.0),
            topology_vector=None,
        )
        assert cache.evict_expired(now=1_030.0) == 0
        assert cache.evict_expired(now=1_100.0) == 1


class TestUnifiedCacheOnDiskReboot:
    def _write(self, tmp: str, payload_entry: dict) -> None:
        cache = UnifiedCalibrationCache(root_dir=tmp)
        key = _unified_key()
        cache.put(
            key,
            UnifiedCacheEntry(kernel_path="k", certified=True, ttl=60.0),
            topology_vector=None,
        )
        path = next(pathlib.Path(tmp).rglob("entry.json"))
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["entry"] = payload_entry
        path.write_text(json.dumps(payload), encoding="utf-8")

    def test_entry_json_holds_measured_at_not_cached_at(self, tmp_path) -> None:
        cache = UnifiedCalibrationCache(root_dir=str(tmp_path))
        key = _unified_key()
        cache.put(
            key,
            UnifiedCacheEntry(kernel_path="k", certified=True, ttl=60.0),
            topology_vector=None,
        )
        path = next(pathlib.Path(tmp_path).rglob("entry.json"))
        entry = json.loads(path.read_text(encoding="utf-8"))["entry"]
        assert "measured_at" in entry and "cached_at" not in entry
        assert entry["measured_at"] > 1_000_000_000

    def test_a_day_old_entry_is_expired_after_restart(self, tmp_path) -> None:
        self._write(
            str(tmp_path),
            {
                "kernel_path": "k",
                "metadata": {},
                "certified": True,
                "measured_at": time.time() - 86_400.0,
                "ttl": 60.0,
            },
        )
        fresh = UnifiedCalibrationCache(root_dir=str(tmp_path))
        assert fresh.get(_unified_key()) is None

    def test_a_legacy_monotonic_entry_is_refused_after_restart(self, tmp_path) -> None:
        """The pre-fix shape: a previous boot's uptime must not read as fresh."""
        self._write(
            str(tmp_path),
            {
                "kernel_path": "k",
                "metadata": {},
                "certified": True,
                "cached_at": time.monotonic() + 50_000.0,
                "ttl": 60.0,
            },
        )
        fresh = UnifiedCalibrationCache(root_dir=str(tmp_path))
        assert fresh.get(_unified_key()) is None
        assert fresh.stats.misses == 1
        assert fresh.stats.evictions == 1

    def test_a_legacy_monotonic_entry_without_ttl_still_loads(self, tmp_path) -> None:
        self._write(
            str(tmp_path),
            {
                "kernel_path": "k",
                "metadata": {},
                "certified": True,
                "cached_at": time.monotonic() + 50_000.0,
                "ttl": None,
            },
        )
        fresh = UnifiedCalibrationCache(root_dir=str(tmp_path))
        loaded = fresh.get(_unified_key())
        assert loaded is not None
        assert loaded.measured_at is None
