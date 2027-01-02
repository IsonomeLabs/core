"""Tests for the read-path pin channel (DEP-070).

Direction 14's answer: the issuer owns the claim + expiry, the verifier owns
refusal as a read-path predicate, refresh is issuer-only.  This module pins the
verifier's half as landed in iteration-073:

* ``CalibrationCache.entry_age(key, now=, max_age=)`` — a computed record
  (``CacheEntryAge``): ``age_s`` from the revision's own ``meta.created_at``,
  ``stale`` True/False/None, ``reason`` naming the case;
* ``CalibrationCache.is_stale(key, now=, max_age=)`` — the predicate;
* ``CalibrationCache.get(key, now=, max_age=)`` — refuses a stale (or
  age-unknown) revision by returning ``None``; ``max_age=None`` is the
  pre-DEP-070 read path verbatim;
* the CLI ``cache lookup --max-age`` — refuses by default with a message
  naming the age and the revision and ``--allow-stale`` overrides it (the
  machine-readable ``--json`` channel is DEP-053, not this item);
* nothing is stored: no field in meta or manifest can hold an owner/pin/expiry
  and a later ``put`` does not carry a stale flag.

The exit question of DEP-070 is answered in
``TestExitQuestion::test_with_an_injected_clock_24h_refuses_and_overrides``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from isonome.cli import app
from isonome.praxis.calibration_cache import (
    CacheEntryAge,
    CacheKey,
    CalibrationCache,
    CertifiedPolicyPackage,
)

KEY = CacheKey(topology_hash="a" * 64, task_type="reach", vla_version="openvla-7b")
H24 = 86400.0


@pytest.fixture()
def cache(tmp_path: Path) -> CalibrationCache:
    c = CalibrationCache(root_dir=tmp_path / "cache")
    c.put(KEY, CertifiedPolicyPackage(manifest={"certified": True, "success_rate": 0.994}))
    return c


def _meta_path(cache: CalibrationCache, key: CacheKey = KEY) -> Path:
    return cache._entry_dir(key, "public") / "meta.json"


def _backdate(cache: CalibrationCache, created_at: float, key: CacheKey = KEY) -> None:
    path = _meta_path(cache, key)
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["created_at"] = created_at
    path.write_text(json.dumps(meta), encoding="utf-8")


def _drop_created_at(cache: CalibrationCache, key: CacheKey = KEY) -> None:
    path = _meta_path(cache, key)
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta.pop("created_at", None)
    path.write_text(json.dumps(meta), encoding="utf-8")


@pytest.fixture()
def runner() -> CliRunner:
    return CliRunner()


def _lookup(cache: CalibrationCache, *extra: str):
    return CliRunner().invoke(
        app,
        [
            "cache",
            "lookup",
            "--cache-root",
            str(cache.root),
            KEY.topology_hash,
            KEY.task_type,
            KEY.vla_version,
            *extra,
        ],
    )


class TestEntryAge:
    def test_a_fresh_entry_is_fresh_and_reports_its_age(self, cache):
        meta = json.loads(_meta_path(cache).read_text(encoding="utf-8"))
        age = cache.entry_age(KEY, now=meta["created_at"] + 30.0, max_age=3600.0)
        assert isinstance(age, CacheEntryAge)
        assert age.revision == 1
        assert age.age_s == pytest.approx(30.0, abs=1e-9)
        assert age.max_age == 3600.0
        assert age.stale is False
        assert age.reason == "fresh"

    def test_age_is_computed_from_meta_created_at(self, cache):
        meta = json.loads(_meta_path(cache).read_text(encoding="utf-8"))
        age = cache.entry_age(KEY, now=meta["created_at"] + 100.0, max_age=3600.0)
        assert age.created_at == meta["created_at"]
        assert age.age_s == pytest.approx(100.0, abs=1e-6)

    def test_a_24h_old_entry_exceeds_a_3600_s_bound(self, cache):
        now = time.time()
        _backdate(cache, now - H24)
        age = cache.entry_age(KEY, now=now, max_age=3600.0)
        assert age.age_s == pytest.approx(H24, abs=1e-6)
        assert age.stale is True
        assert age.reason == "max_age_exceeded"

    def test_the_boundary_is_strictly_greater_than(self, cache):
        now = time.time()
        _backdate(cache, now - 3600.0)
        age = cache.entry_age(KEY, now=now, max_age=3600.0)
        assert age.age_s == pytest.approx(3600.0, abs=1e-6)
        assert age.stale is False
        assert age.reason == "fresh"
        assert cache.entry_age(KEY, now=now + 1.0, max_age=3600.0).stale is True

    def test_without_a_bound_the_age_is_reported_and_not_stale(self, cache):
        now = time.time()
        _backdate(cache, now - H24)
        age = cache.entry_age(KEY, now=now)
        assert age.age_s == pytest.approx(H24, abs=1e-6)
        assert age.max_age is None
        assert age.stale is False
        assert age.reason == "no_max_age"

    def test_a_missing_created_at_is_undecidable_not_fresh(self, cache):
        _drop_created_at(cache)
        age = cache.entry_age(KEY, now=time.time(), max_age=3600.0)
        assert age.created_at is None
        assert age.age_s is None
        assert age.stale is None
        assert age.reason == "unknown_age"

    def test_no_entry_returns_none(self, cache):
        other = CacheKey(topology_hash="b" * 64, task_type="reach", vla_version="v9")
        assert cache.entry_age(other, now=time.time(), max_age=3600.0) is None

    def test_an_archived_revision_carries_its_own_created_at(self, cache):
        # put again: revision 1 is archived with the old stamp, revision 2 is new
        now = time.time()
        _backdate(cache, now - H24)
        cache.put(
            KEY,
            CertifiedPolicyPackage(manifest={"certified": True, "success_rate": 0.9}),
        )
        old = cache.entry_age(KEY, revision=1, now=now, max_age=3600.0)
        new = cache.entry_age(KEY, revision=2, now=now, max_age=3600.0)
        assert old.revision == 1 and old.stale is True
        assert new.revision == 2 and new.stale is False
        assert old.created_at < new.created_at

    def test_reading_the_age_does_not_write_the_entry(self, cache):
        before = _meta_path(cache).read_bytes()
        pkg_before = (cache._entry_dir(KEY, "public") / "package.json").read_bytes()
        cache.entry_age(KEY, now=time.time() + H24, max_age=3600.0)
        cache.is_stale(KEY, now=time.time() + H24, max_age=3600.0)
        assert cache.get(KEY, now=time.time() + H24, max_age=3600.0) is None
        assert _meta_path(cache).read_bytes() == before
        assert (cache._entry_dir(KEY, "public") / "package.json").read_bytes() == pkg_before

    def test_no_owner_field_can_hold_a_pin(self, cache):
        meta = json.loads(_meta_path(cache).read_text(encoding="utf-8"))
        manifest = json.loads(
            (cache._entry_dir(KEY, "public") / "package.json").read_text(encoding="utf-8")
        )["manifest"]
        tokens = ("owner", "pin", "lock", "hold", "freeze", "review", "deprecat",
                  "expire", "expiry", "max_age", "stale", "revok")
        fields = list(meta) + list(manifest)
        assert [f for f in fields if any(t in f.lower() for t in tokens)] == []
        assert sorted(meta) == [
            "created_at",
            "key",
            "namespace",
            "revision",
            "topology_vector",
        ]


class TestIsStale:
    def test_the_predicate_is_true_past_the_bound(self, cache):
        now = time.time()
        _backdate(cache, now - H24)
        assert cache.is_stale(KEY, now=now, max_age=3600.0) is True
        assert cache.is_stale(KEY, now=now, max_age=2 * H24) is False

    def test_the_predicate_is_false_without_a_bound(self, cache):
        now = time.time()
        _backdate(cache, now - H24)
        assert cache.is_stale(KEY, now=now) is False

    def test_the_predicate_is_none_when_undecidable(self, cache):
        _drop_created_at(cache)
        assert cache.is_stale(KEY, now=time.time(), max_age=3600.0) is None
        other = CacheKey(topology_hash="c" * 64, task_type="reach", vla_version="v9")
        assert cache.is_stale(other, now=time.time(), max_age=3600.0) is None


class TestGetRefusal:
    def test_default_get_is_unchanged(self, cache):
        now = time.time()
        _backdate(cache, now - H24)
        assert cache.get(KEY) is not None
        assert cache.get(KEY, now=now) is not None

    def test_get_refuses_a_stale_revision_under_a_bound(self, cache):
        now = time.time()
        _backdate(cache, now - H24)
        assert cache.get(KEY, now=now, max_age=3600.0) is None
        assert cache.get(KEY, now=now, max_age=2 * H24) is not None

    def test_get_refuses_an_unknown_age_under_a_bound(self, cache):
        _drop_created_at(cache)
        assert cache.get(KEY, now=time.time(), max_age=3600.0) is None
        assert cache.get(KEY, now=time.time()) is not None

    def test_get_on_a_missing_entry_is_still_none(self, cache):
        other = CacheKey(topology_hash="d" * 64, task_type="reach", vla_version="v9")
        assert cache.get(other, now=time.time(), max_age=3600.0) is None

    def test_a_refused_revision_is_still_readable_without_the_bound(self, cache):
        now = time.time()
        _backdate(cache, now - H24)
        assert cache.get(KEY, now=now, max_age=3600.0) is None
        assert cache.get(KEY).manifest["success_rate"] == 0.994


class TestCliLookupPin:
    def test_fresh_entry_passes_under_max_age(self, cache):
        result = _lookup(cache, "--max-age", "3600")
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["exact_match"] is not None
        assert data["max_age"] == 3600.0
        assert data["stale"] is False
        assert data["age_s"] is not None and data["age_s"] < 60.0

    def test_stale_entry_is_refused_by_default_naming_age_and_revision(self, cache):
        _backdate(cache, time.time() - H24)
        result = _lookup(cache, "--max-age", "3600")
        assert result.exit_code == 4
        assert "revision 1" in result.output
        assert "age 86400s" in result.output
        assert "--max-age 3600s" in result.output
        assert "--allow-stale" in result.output
        assert "exact_match" not in result.output

    def test_allow_stale_overrides_the_refusal(self, cache):
        _backdate(cache, time.time() - H24)
        result = _lookup(cache, "--max-age", "3600", "--allow-stale")
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["exact_match"] is not None
        assert data["stale"] is True
        assert data["age_s"] == pytest.approx(H24, abs=5.0)

    def test_without_max_age_the_lookup_is_unchanged(self, cache):
        _backdate(cache, time.time() - H24)
        result = _lookup(cache)
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["exact_match"] is not None
        assert data["stale"] is False
        assert data["max_age"] is None

    def test_unknown_age_is_refused_under_a_bound(self, cache):
        _drop_created_at(cache)
        result = _lookup(cache, "--max-age", "3600")
        assert result.exit_code == 4
        assert "age unknown" in result.output
        assert "--allow-stale" in result.output

    def test_uncertified_still_refused_and_the_orders_are_explicit(self, cache):
        cache.put(
            KEY,
            CertifiedPolicyPackage(manifest={"certified": False, "success_rate": 0.1}),
        )
        _backdate(cache, time.time() - 100.0)
        result = _lookup(cache, "--max-age", "3600")
        assert result.exit_code == 4
        assert "uncertified" in result.output
        # --include-uncertified alone still refuses a stale entry under the bound
        result = _lookup(cache, "--max-age", "1", "--include-uncertified")
        assert result.exit_code == 4
        assert "stale" in result.output
        # both overrides read it
        result = _lookup(
            cache, "--max-age", "1", "--include-uncertified", "--allow-stale"
        )
        assert result.exit_code == 0, result.output


class TestExitQuestion:
    def test_with_an_injected_clock_24h_refuses_and_overrides(self, cache):
        """DEP-070 exit question: 24 h past created_at, under --max-age 3600 —
        fresh passes, 24 h refuses, --allow-stale returns it."""
        now = time.time()
        fresh = _lookup(cache, "--max-age", "3600")
        assert fresh.exit_code == 0

        _backdate(cache, now - H24)
        stale = _lookup(cache, "--max-age", "3600")
        assert stale.exit_code == 4
        allowed = _lookup(cache, "--max-age", "3600", "--allow-stale")
        assert allowed.exit_code == 0
        assert json.loads(allowed.output)["exact_match"] is not None

        # and in-process, at the same injected clock
        assert cache.get(KEY, now=now, max_age=3600.0) is None
        assert cache.get(KEY, now=now - 2 * H24, max_age=3600.0) is not None
