"""Cache TTL · wall-clock contract — the dashboard's read of DEP-059.

Stacked on the calibration-cache trend: the panel is the *static twin* of
``examples/cache_coherence_probe.py --cell H`` — the same claims measured two
ways.  The source side reads the two cache modules with ``ast`` (dataclass
fields, their default factories, the keys ``to_dict`` serializes, whether
``is_expired_at`` exists, whether ``get``/``has``/``evict_expired`` accept an
injectable ``now``).  The behaviour side round-trips an entry through a
temporary ``UnifiedCalibrationCache(root_dir=...)`` and a
``CalibrationCache`` without sleeping (every age is injected).

The contract (iteration-063):

    the persisted stamp is a wall clock (``measured_at``, epoch) and it is the
    only stamp serialized; ``cached_at`` (``time.monotonic``) stays in-process;
    a TTL on a payload with no readable wall stamp is refused (expired), never
    read as fresh; an expired read counts an eviction as well as a miss; the
    clock is injectable (``now=``) so tests and the panel cannot drift.

``flags["dep059"]`` fires when any of those five statements stops holding, so
a regression shows up here before the probe is re-run.
"""

from __future__ import annotations

import ast
import json
import pathlib
import tempfile
import time
from typing import Any

CORE_SOURCE = "isonome/core/calibration_cache.py"
UNIFIED_SOURCE = "isonome/core/unified_calibration_cache.py"

CORE_ENTRY = "CalibrationCacheEntry"
UNIFIED_ENTRY = "UnifiedCacheEntry"

# the fix is a wall clock; anything below this is a monotonic-ish small number
EPOCH_FLOOR = 1_000_000_000.0


# ── static: AST reads of the two modules ───────────────────────────────


def _class_fields(tree: ast.Module, class_name: str) -> dict[str, dict[str, Any]]:
    """Annotated fields of ``class_name`` with their default expressions."""
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            out: dict[str, dict[str, Any]] = {}
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(
                    stmt.target, ast.Name
                ):
                    default = None
                    if stmt.value is not None:
                        default = ast.unparse(stmt.value)
                    out[stmt.target.id] = {
                        "annotation": ast.unparse(stmt.annotation),
                        "default": default,
                    }
            return out
    return {}


def _method(
    tree: ast.Module, class_name: str, method_name: str
) -> ast.FunctionDef | None:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for stmt in node.body:
                if isinstance(stmt, ast.FunctionDef) and stmt.name == method_name:
                    return stmt
    return None


def _to_dict_keys(method: ast.FunctionDef | None) -> list[str]:
    """String keys of the dict returned by ``to_dict`` (AST only)."""
    if method is None:
        return []
    keys: list[str] = []
    for node in ast.walk(method):
        if isinstance(node, ast.Dict):
            for k in node.keys:
                if (
                    isinstance(k, ast.Constant)
                    and isinstance(k.value, str)
                    and k.value not in keys
                ):
                    keys.append(k.value)
    return keys


def _factory_name(default: str | None) -> str | None:
    """``field(default_factory=time.time)`` → ``time.time``."""
    if not default or "default_factory" not in default:
        return None
    tree = ast.parse(default, mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "default_factory":
            return ast.unparse(node.value)
    return None


def _params(method: ast.FunctionDef | None) -> set[str]:
    if method is None:
        return set()
    a = method.args
    return {n.arg for n in list(a.args) + list(a.posonlyargs) + list(a.kwonlyargs)}


def _account(node: ast.AST, name: str, attr: str) -> bool:
    """True when ``node`` contains an attribute ``<name>.<attr>`` or ``.<attr>``."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and sub.attr == attr:
            if isinstance(sub.value, ast.Name) and sub.value.id == name:
                return True
            if name == "":
                return True
    return False


def _static_facts(tree: ast.Module, entry: str) -> dict[str, Any]:
    fields = _class_fields(tree, entry)
    to_dict = _method(tree, entry, "to_dict")
    keys = _to_dict_keys(to_dict)
    cache_cls = "CalibrationCache" if entry == CORE_ENTRY else "UnifiedCalibrationCache"
    return {
        "fields": sorted(fields),
        "field_defaults": {
            "cached_at": _factory_name(fields.get("cached_at", {}).get("default")),
            "measured_at": _factory_name(fields.get("measured_at", {}).get("default")),
        },
        "to_dict_keys": sorted(keys),
        "cached_at_serialized": "cached_at" in keys,
        "measured_at_serialized": "measured_at" in keys,
        "is_expired_at_defined": _method(tree, entry, "is_expired_at") is not None,
        "is_expired_property": _method(tree, entry, "is_expired") is not None,
        "expired_at_reads_measured_at": (
            _method(tree, entry, "is_expired_at") is not None
            and _account(_method(tree, entry, "is_expired_at"), "self", "measured_at")
        ),
        "cache_now_params": {
            name: "now" in _params(_method(tree, cache_cls, name))
            for name in ("get", "has", "evict_expired")
        },
    }


def _static(root: pathlib.Path) -> tuple[dict[str, Any], dict[str, bool]]:
    out: dict[str, Any] = {"available": False}
    presence = {"core": False, "unified": False}
    for side, rel, entry in (
        ("core", CORE_SOURCE, CORE_ENTRY),
        ("unified", UNIFIED_SOURCE, UNIFIED_ENTRY),
    ):
        path = root / rel
        if not path.exists():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        out[side] = _static_facts(tree, entry)
        presence[side] = True
    out["available"] = all(presence.values())
    return out, presence


# ── behaviour: round-trips, no sleeping ───────────────────────────────


def _measure() -> dict[str, Any]:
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

    key = UnifiedCacheKey("a" * 64, "reach", "v1")
    ckey = CalibrationCacheKey("a" * 64, "reach", "v1")
    wall = time.time()
    out: dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmp:
        cache = UnifiedCalibrationCache(root_dir=tmp)
        cache.put(key, UnifiedCacheEntry(kernel_path="k", certified=True, ttl=60.0))
        path = next(pathlib.Path(tmp).rglob("entry.json"))
        payload = json.loads(path.read_text(encoding="utf-8"))
        entry_payload = payload["entry"]
        out["stored_entry_keys"] = sorted(entry_payload)
        out["stored_measured_at_key"] = (
            "measured_at" if "measured_at" in entry_payload else "cached_at"
        )
        out["stored_measured_at_is_epoch"] = (
            float(entry_payload.get("measured_at") or 0.0) > EPOCH_FLOOR
        )
        out["monotonic_cached_at_serialized"] = "cached_at" in entry_payload

        def _rewrite(mutate: Any) -> None:
            p = json.loads(path.read_text(encoding="utf-8"))
            mutate(p["entry"])
            path.write_text(json.dumps(p), encoding="utf-8")

        # (1) same boot: an entry older than its TTL expires on read.
        _rewrite(lambda e: e.__setitem__("measured_at", wall - 120.0))
        out["same_boot_expiry_on_read"] = (
            UnifiedCalibrationCache(root_dir=tmp).get(key) is None
        )

        # (2) "reboot": a 24 h-old wall stamp is expired by a fresh process.
        _rewrite(lambda e: e.__setitem__("measured_at", wall - 86_400.0))
        aged = UnifiedCalibrationCache(root_dir=tmp).get(key)
        out["reboot_24h_entry_loads"] = aged is not None
        out["reboot_entry_treated_as_fresh"] = aged is not None

        # (3) a pre-fix payload: monotonic cached_at only, TTL yes → refused.
        def _legacy(e: dict[str, Any]) -> None:
            e.pop("measured_at", None)
            e["cached_at"] = time.monotonic() + 50_000.0
            e["ttl"] = 60.0

        _rewrite(_legacy)
        out["legacy_monotonic_stamp_refused"] = (
            UnifiedCalibrationCache(root_dir=tmp).get(key) is None
        )

        # (3b) the same payload with ttl=None must still load (no upgrade cliff).
        _rewrite(lambda e: e.__setitem__("ttl", None))
        out["legacy_no_ttl_still_loads"] = (
            UnifiedCalibrationCache(root_dir=tmp).get(key) is not None
        )

    # (4) the wall clock is injectable on both caches.
    clocked = UnifiedCalibrationCache()
    ik = UnifiedCacheKey("f" * 64, "reach", "v1")
    clocked.put(
        ik,
        UnifiedCacheEntry(
            kernel_path="k", certified=True, ttl=60.0, measured_at=1000.0
        ),
    )
    out["injectable_clock_hit_at_next_minute"] = clocked.get(ik, now=1030.0) is not None
    out["injectable_clock_miss_past_ttl"] = clocked.get(ik, now=1100.0) is None
    out["unified_evictions_counted_on_expired_read"] = clocked.stats.evictions >= 1

    # (5) core: wall stamp round-trips; expiry reads measured_at, not the
    # monotonic cached_at; an expired read counts an eviction.
    core = CalibrationCache()
    entry = CalibrationCacheEntry(kernel_path="k", certified=True, ttl=60.0)
    restored = CalibrationCacheEntry.from_dict(entry.to_dict())
    out["core_roundtrip_preserves_measured_at"] = (
        restored.measured_at == entry.measured_at
    )
    out["core_expired_at_reads_measured_at"] = CalibrationCacheEntry(
        kernel_path="k", certified=True, ttl=60.0, measured_at=1000.0
    ).is_expired_at(1100.0)

    future = CalibrationCacheEntry(
        kernel_path="k",
        certified=True,
        cached_at=time.monotonic() + 50_000.0,
        ttl=60.0,
    )
    out["core_future_monotonic_stamp_does_not_decide"] = future.is_expired is False

    core.put(
        ckey,
        CalibrationCacheEntry(
            kernel_path="k", certified=True, ttl=60.0, measured_at=1000.0
        ),
    )
    before = {
        "hits": core.stats.hits,
        "misses": core.stats.misses,
        "evictions": core.stats.evictions,
        "puts": core.stats.puts,
    }
    out["core_expired_read_returns_none"] = core.get(ckey, now=1100.0) is None
    after = {
        "hits": core.stats.hits,
        "misses": core.stats.misses,
        "evictions": core.stats.evictions,
        "puts": core.stats.puts,
    }
    out["core_stats_before_expired_get"] = before
    out["core_stats_after_expired_get"] = after
    out["evictions_counted_on_expired_read"] = (
        after["evictions"] == before["evictions"] + 1
    )

    clocked_core = CalibrationCache()
    clocked_core.put(
        ckey,
        CalibrationCacheEntry(
            kernel_path="k", certified=True, ttl=60.0, measured_at=1000.0
        ),
    )
    out["core_clock_hit_inside_ttl"] = clocked_core.get(ckey, now=1030.0) is not None
    out["core_clock_miss_past_ttl"] = clocked_core.get(ckey, now=1100.0) is None
    return out


# ── contract checks ────────────────────────────────────────────────────


def _contract(static: dict[str, Any], measured: dict[str, Any]) -> dict[str, bool]:
    core = static.get("core", {})
    unified = static.get("unified", {})
    return {
        # the one stamp serialized is the wall clock
        "one_wall_stamp_serialized": bool(
            measured.get("stored_measured_at_is_epoch")
            and not measured.get("monotonic_cached_at_serialized")
            and unified.get("measured_at_serialized")
            and not unified.get("cached_at_serialized")
            and core.get("measured_at_serialized")
            and not core.get("cached_at_serialized")
        ),
        # both entries default measured_at to time.time, cached_at to monotonic
        "defaults_wall_and_monotonic": bool(
            core.get("field_defaults", {}).get("measured_at") == "time.time"
            and unified.get("field_defaults", {}).get("measured_at") == "time.time"
            and core.get("field_defaults", {}).get("cached_at") == "time.monotonic"
            and unified.get("field_defaults", {}).get("cached_at") == "time.monotonic"
        ),
        # an unreadable clock is refused, and ttl=None still loads
        "unreadable_clock_refused": bool(
            measured.get("legacy_monotonic_stamp_refused")
            and measured.get("legacy_no_ttl_still_loads")
            and core.get("is_expired_at_defined")
            and unified.get("is_expired_at_defined")
            and core.get("expired_at_reads_measured_at")
            and unified.get("expired_at_reads_measured_at")
        ),
        # a 24 h-old stamp expires for a fresh process
        "reboot_does_not_extend_ttl": bool(
            measured.get("same_boot_expiry_on_read")
            and not measured.get("reboot_entry_treated_as_fresh")
        ),
        # the clock is injectable, so nobody has to sleep
        "clock_injectable": bool(
            measured.get("injectable_clock_hit_at_next_minute")
            and measured.get("injectable_clock_miss_past_ttl")
            and all(unified.get("cache_now_params", {}).values())
            and all(core.get("cache_now_params", {}).values())
        ),
        # an expired read is an eviction
        "expired_read_is_an_eviction": bool(
            measured.get("evictions_counted_on_expired_read")
            and measured.get("unified_evictions_counted_on_expired_read")
        ),
    }


def analyze(root: pathlib.Path | str) -> dict[str, Any]:
    """Measure the cache TTL contract from ``root`` (static) plus a round-trip."""
    root = pathlib.Path(root)
    static, presence = _static(root)
    if not static.get("available"):
        return {
            "available": False,
            "root": str(root),
            "sources": {"core": presence["core"], "unified": presence["unified"]},
            "flags": {"dep059": True},
        }
    try:
        measured = _measure()
        error = None
    except Exception as exc:  # noqa: BLE001 - a broken cache must render as a broken panel
        measured = {}
        error = f"{type(exc).__name__}: {exc}"

    contract = _contract(static, measured) if measured else {}
    flags = {"dep059": bool(error) or not contract or not all(contract.values())}

    return {
        "available": True,
        "root": str(root),
        "measured_by": "ast+roundtrip",
        "sources": {"core": CORE_SOURCE, "unified": UNIFIED_SOURCE},
        "static": static,
        "measured": measured,
        "contract": contract,
        "contract_held": sum(1 for v in contract.values() if v),
        "contract_total": len(contract),
        "error": error,
        "flags": flags,
    }
