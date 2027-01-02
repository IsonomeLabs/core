"""Isonome Framework Developer Dashboard — HTTP Server.

Serves a real-time visualization dashboard for the isonome agent framework.
Provides:
  /              — Dashboard HTML
  /api/state     — Full agent state as JSON (tensions, lifecycle, stats)
  /api/fleet     — Read-only fleet view over several agents (coupling_w=0.0)
  /sim           — URDF Sim Scaffold (new)
  /api/upload-urdf — Upload URDF or ZIP bundle
  /api/sim/stream — MJPEG proxy to Isaac Sim / mock bridge

Run: python server.py [--port 8420] [--demo]
"""

from __future__ import annotations

import argparse
import inspect
import io
import json
import math
import random
import shutil
import socket
import statistics
import sys
import tempfile
import threading
import time
import zipfile
from email.parser import BytesParser
from email.policy import default
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from typing import Any

# Ensure project root is on path for isonome imports
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ── Sim Scaffold Constants ───────────────────────────────────────

MJPEG_PROXY_HOST = "localhost"
MJPEG_PROXY_PORT = 8766  # Isaac Sim or mock bridge MJPEG port
SIM_UPLOAD_DIR = Path(tempfile.gettempdir()) / "isonome_uploads"
SIM_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# ── Isonome imports ──────────────────────────────────────────────

from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.praxis.pillar import PraxisPillar
from isonome.praxis.orchestrator import Action, ActionRisk, RetryPolicy
from isonome.mneme.pillar import MnemePillar
from isonome.equilibrium.velocity import TensionVelocityTracker
from isonome.equilibrium.cooldown import FeedbackCooldownManager
from isonome.equilibrium.event_log import TensionEventLog, TensionEventType
from isonome.equilibrium import AdaptiveDampingController
from isonome.equilibrium.fleet import FleetTensionView
from isonome.equilibrium.health import EquilibriumHealthScore
from isonome.equilibrium.convergence import ConvergenceDetector
from isonome.equilibrium.safety_filter import TensionSafetyFilter
from isonome.types import Task
from isonome.utils.rankstats import permutation_p, spearman


# ── Agent State Extractor ────────────────────────────────────────

#: Retention horizon below which an entry counts as "expiring soon" (seconds).
EXPIRING_SOON_SECONDS = 300.0
#: Age of the stalest decay anchor past which decay is reported as stale (seconds).
#: A bound pillar consolidates once per tick, so on a live 1 s dashboard the
#: stalest anchor is well under a second; 30 s means consolidation stopped.
DECAY_STALE_SECONDS = 30.0


def _mneme_retention(
    mm: Any,
    *,
    now: float | None = None,
    engine_bound: bool | None = None,
) -> dict[str, Any]:
    """Retention view over the three memory tiers (DEP-015, DEP-016).

    Decay is *incremental* (iteration-040): an entry's ``strength`` is as of
    ``entry.decay_anchor()`` (``last_decayed``, or ``last_rehearsed`` for a
    fresh / pre-DEP-015 entry) and ``forget(t)`` charges only ``t - anchor``.
    Time-to-prune is therefore predicted from the anchor and the effective
    half-life (``base_half_life * 1.5**rehearsals``) — never from how many
    times ``forget()`` was called.

    ``engine_bound`` reports whether the pillar is bound to the agent engine
    (iteration-041). A pillar without an engine keeps ``_equilibrium_view`` at
    None, so ``process_queued`` never calls ``_on_equilibrium_sync``: no
    per-tick consolidation, no momentum-aware threshold modulation, no
    cross-pillar modulation and no stress-reactive feedback (its only
    consolidation path left is an external ``update_tension_profile()`` call).
    Decay liveness is ``decay_stale``: a live loop refreshes every anchor once
    per tick, so a stale anchor means consolidation stopped.
    """
    now = time.time() if now is None else now
    threshold = float(getattr(mm, "FORGET_THRESHOLD", 0.05))
    collections = [
        ("working", getattr(mm, "_working", None) or {}),
        ("episodic", getattr(mm, "_episodic", None) or {}),
        ("semantic", getattr(mm, "_semantic", None) or {}),
    ]

    def _predict(entry: Any) -> tuple[float, float, float, float]:
        """(half_life_s, ttl_s, anchor, lag_s) for one entry at ``now``."""
        half_life = float(entry.base_half_life) * (1.5 ** int(entry.rehearsal_count))
        if half_life <= 0 or entry.strength <= threshold:
            ttl = 0.0
        else:
            ttl = half_life * math.log2(entry.strength / threshold)
        anchor = float(entry.decay_anchor()) if hasattr(entry, "decay_anchor") else float(entry.last_rehearsed)
        return half_life, max(0.0, ttl), anchor, max(0.0, now - anchor)

    tiers: dict[str, dict[str, Any]] = {}
    weakest: list[dict[str, Any]] = []
    all_entries = 0
    anchored_entries = 0
    stalest_lag = 0.0
    max_pending_loss = 0.0

    for name, collection in collections:
        entries = list(collection.values())
        all_entries += len(entries)
        strengths: list[float] = []
        half_lives: list[float] = []
        ttls: list[float] = []
        expiring = 0
        for entry in entries:
            half_life, ttl, _anchor, lag = _predict(entry)
            strengths.append(float(entry.strength))
            half_lives.append(half_life)
            ttls.append(ttl)
            stalest_lag = max(stalest_lag, lag)
            if entry.strength > threshold and half_life > 0 and lag > 0:
                max_pending_loss = max(max_pending_loss, 1.0 - 2.0 ** (-lag / half_life))
            if getattr(entry, "last_decayed", None) is not None:
                anchored_entries += 1
            if ttl < EXPIRING_SOON_SECONDS:
                expiring += 1
            weakest.append(
                {
                    "id": str(entry.id)[:8],
                    "tier": name,
                    "strength": round(float(entry.strength), 4),
                    "significance": round(float(entry.significance), 3),
                    "half_life_s": round(half_life, 1),
                    "ttl_s": round(ttl, 1),
                    "rehearsals": int(entry.rehearsal_count),
                    "age_s": round(max(0.0, now - float(entry.created_at)), 1),
                    "anchored": getattr(entry, "last_decayed", None) is not None,
                }
            )
        tiers[name] = {
            "count": len(entries),
            "mean_strength": round(sum(strengths) / len(strengths), 4) if strengths else None,
            "median_strength": round(statistics.median(strengths), 4) if strengths else None,
            "min_strength": round(min(strengths), 4) if strengths else None,
            "max_strength": round(max(strengths), 4) if strengths else None,
            "median_half_life_s": round(statistics.median(half_lives), 1) if half_lives else None,
            "median_ttl_s": round(statistics.median(ttls), 1) if ttls else None,
            "min_ttl_s": round(min(ttls), 1) if ttls else None,
            "expiring_soon": expiring,
        }

    weakest.sort(key=lambda w: (w["ttl_s"], w["strength"]))
    legacy = all_entries - anchored_entries
    episodic_capacity = int(getattr(mm, "EPISODIC_CAPACITY", 1000))
    return {
        "prune_threshold": threshold,
        "computed_at": round(now, 3),
        "total_entries": all_entries,
        "anchored_entries": anchored_entries,
        "legacy_anchor_entries": legacy,
        "incremental_decay": bool(all_entries > 0 and legacy == 0),
        "engine_bound": engine_bound,
        "decay_lag_s": round(stalest_lag, 2),
        "decay_stale": bool(all_entries > 0 and stalest_lag > DECAY_STALE_SECONDS),
        "decay_lag_ratio": round(max_pending_loss, 5),
        "expiring_soon_threshold_s": EXPIRING_SOON_SECONDS,
        # One consolidate() sweeps every tier (phase 1 forgets over working,
        # episodic and semantic), so its cost is the whole store.  With
        # EPISODIC_CAPACITY=1000 the call that crosses the capacity boundary
        # prunes synchronously inside the tick (DEP-017 measurements).
        "consolidate_drain_entries": all_entries,
        "episodic_capacity": episodic_capacity,
        "episodic_headroom": max(0, episodic_capacity - tiers["episodic"]["count"]),
        # DEP-014 is open: the TTL column assumes an exponential half-life
        # (base * 1.5**rehearsals); the research rejects that family.
        "retention_law_validated": False,
        "tiers": tiers,
        "weakest": weakest[:5],
    }


# ── Mneme clock contract (DEP-023 + DEP-024 resolved) ─────────────
#
# Iteration-049 threaded an injected clock through every Mneme mutator
# (recall / rehearse / rehearse_by_tags / rehearse_due_candidates, on top of
# consolidate's iter-040 now=).  ``store()`` still has no clock (DEP-024) and
# therefore ``access()``/``rehearse()`` stamp ``t`` unconditionally with no
# anchor clamp — the caller's contract is a monotone clock.  This block is a
# runtime check of both facts plus a scan of the live store's anchors, because
# the retention panel above computes every lag/TTL against the wall clock and a
# future anchor (or an injected-epoch store) silently reads as "fresh".

#: A timestamp at/above this is a wall-clock epoch stamp (2001-09-09 onwards).
WALL_EPOCH_MIN = 1e9
#: A timestamp below this is a driven/probe clock (t0 = 1000 in the probes),
#: not a date.
INJECTED_EPOCH_MAX = 1e8
#: A decay anchor this far past ``now`` is clock skew / a driven-clock store:
#: ``_mneme_retention`` clamps lag to ``max(0, now - anchor)``, so it reads 0.
FUTURE_ANCHOR_EPS = 1.0
#: Seconds a store()'d entry may differ from the wall clock before it counts as
#: "not born on the wall".
STORE_BORN_WALL_TOLERANCE = 60.0

_CLOCK_SELF_TEST_CACHE: dict[str, Any] | None = None


def _clock_self_test(refresh: bool = False) -> dict[str, Any]:
    """Run the DEP-023 / DEP-024 clock contract on a throwaway Mneme store.

    Read-only w.r.t. the live agent: a fresh ``HierarchicalMneme`` is created,
    one entry stored on an injected clock ``t0 = 1000.0`` with
    ``store(now=t0)`` (DEP-024 — no private back-dating) and then driven
    through each mutator.  Every cell asserts the stamped value itself
    rather than trusting the signature — ``rehearse_due_candidates`` accepted
    ``current_time`` and dropped it before iter-049, so "accepts a clock" and
    "honours a clock" are different claims.
    """
    global _CLOCK_SELF_TEST_CACHE
    if _CLOCK_SELF_TEST_CACHE is not None and not refresh:
        return _CLOCK_SELF_TEST_CACHE

    from isonome.mneme.hierarchical import HierarchicalMneme

    t0 = 1000.0
    hour = 3600.0
    res: dict[str, Any] = {"t0": t0}

    # DEP-024: store() honours an injected clock — the entry is born at t0.
    mm = HierarchicalMneme()
    entry = mm.store(
        "clock contract probe", significance=0.5, tags=("clockprobe",), now=t0
    )
    res["store_honoured"] = bool(
        entry.created_at == t0
        and entry.last_accessed == t0
        and entry.last_rehearsed == t0
        and entry.last_decayed is None
    )

    # The default path (no clock) must still birth entries on the wall.
    wall_before = time.time()
    wall_entry = HierarchicalMneme().store("clock contract default probe", significance=0.5)
    wall_after = time.time()
    res["store_born_wall"] = bool(
        wall_entry.created_at >= wall_before - 1.0
        and wall_entry.created_at <= wall_after + STORE_BORN_WALL_TOLERANCE
    )

    at = t0 + 3 * hour
    got = mm.recall("clock contract probe", max_results=1, now=at)
    res["recall_honoured"] = bool(got) and got[0].last_decayed == at and got[0].last_accessed == at
    stored = mm._working.get(entry.id)
    res["recall_stored_honoured"] = bool(stored) and stored.last_decayed == at

    # The default path (no clock) must still stamp wall time — the iter-049 fix
    # is a keyword, not a changed default.
    got_default = mm.recall("clock contract probe", max_results=1)
    res["default_stamps_wall"] = bool(got_default) and float(
        got_default[0].last_decayed or 0.0
    ) >= WALL_EPOCH_MIN

    # No anchor clamp (DEP-024): a backwards clock moves the anchor backwards.
    back = at - 100.0
    got_back = mm.recall("clock contract probe", max_results=1, now=back)
    res["backwards_moves_anchor"] = bool(got_back) and got_back[0].last_decayed == back

    reh = t0 + 4 * hour
    r = mm.rehearse(entry.id, now=reh)
    res["rehearse_honoured"] = bool(r) and r.last_rehearsed == reh and r.last_decayed == reh

    bt = t0 + 5 * hour
    n_tags = mm.rehearse_by_tags(frozenset({"clockprobe"}), now=bt)
    after_tags = mm._working.get(entry.id)
    res["rehearse_by_tags_honoured"] = (
        n_tags == 1 and bool(after_tags) and after_tags.last_decayed == bt
    )

    far = t0 + float(getattr(mm._rehearsal_scheduler, "_max_interval", 30 * 24 * hour)) + 60.0
    n_due = mm.rehearse_due_candidates(current_time=far)
    after_due = mm._working.get(entry.id)
    res["rehearse_due_honoured"] = (
        n_due >= 1 and bool(after_due) and after_due.last_rehearsed == far
    )

    res["passed"] = bool(
        res["store_honoured"]
        and res["store_born_wall"]
        and res["recall_honoured"]
        and res["recall_stored_honoured"]
        and res["default_stamps_wall"]
        and res["backwards_moves_anchor"]
        and res["rehearse_honoured"]
        and res["rehearse_by_tags_honoured"]
        and res["rehearse_due_honoured"]
    )
    _CLOCK_SELF_TEST_CACHE = res
    return res


def _mneme_clock_state(mm: Any, *, now: float | None = None) -> dict[str, Any]:
    """Clock contract + anchor integrity for the live Mneme store.

    ``mutators`` is a runtime signature read (which entry points accept a
    clock), ``self_test`` is the behavioural check on a throwaway store, and
    the anchor scan reports whether the *live* store's timestamps are wall
    epoch, an injected epoch, or mixed — plus any entry whose anchor is in
    ``now``'s future (which the retention panel would report as lag 0).
    """
    now = time.time() if now is None else now

    def _accepts(fn: Any, *names: str) -> bool:
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        return any(n in params for n in names)

    mutators = {
        "consolidate": _accepts(getattr(mm, "consolidate", None), "now"),
        "recall": _accepts(getattr(mm, "recall", None), "now"),
        "rehearse": _accepts(getattr(mm, "rehearse", None), "now"),
        "rehearse_by_tags": _accepts(getattr(mm, "rehearse_by_tags", None), "now"),
        "rehearse_due_candidates": _accepts(
            getattr(mm, "rehearse_due_candidates", None), "current_time"
        ),
        "store": _accepts(getattr(mm, "store", None), "now"),
    }
    clocked = (
        "consolidate",
        "recall",
        "rehearse",
        "rehearse_by_tags",
        "rehearse_due_candidates",
        "store",
    )
    threaded = [name for name in clocked if mutators.get(name)]

    anchors: list[float] = []
    created: list[float] = []
    future: list[dict[str, Any]] = []
    before_created = 0
    scanned = 0
    for tier_name in ("working", "episodic", "semantic"):
        collection = getattr(mm, f"_{tier_name}", None) or {}
        for entry in collection.values():
            scanned += 1
            anchor = float(entry.decay_anchor()) if hasattr(entry, "decay_anchor") else float(
                entry.last_rehearsed
            )
            born = float(entry.created_at)
            anchors.append(anchor)
            created.append(born)
            if anchor > now + FUTURE_ANCHOR_EPS:
                future.append(
                    {
                        "id": str(entry.id)[:8],
                        "tier": tier_name,
                        "ahead_s": round(anchor - now, 1),
                    }
                )
            if anchor < born - 1e-6:
                before_created += 1

    stamps = anchors + created
    if not stamps:
        epoch = "empty"
    elif min(stamps) >= WALL_EPOCH_MIN:
        epoch = "wall"
    elif max(stamps) < INJECTED_EPOCH_MAX:
        epoch = "injected"
    else:
        epoch = "mixed"

    self_test = _clock_self_test()
    return {
        "computed_at": round(now, 3),
        "entries_scanned": scanned,
        "mutators": mutators,
        "threaded": threaded,
        "threaded_count": len(threaded),
        "threaded_total": len(clocked),
        "store_wall_bound": not mutators.get("store", False),
        "epoch": epoch,
        "anchor_min": round(min(anchors), 3) if anchors else None,
        "anchor_max": round(max(anchors), 3) if anchors else None,
        "anchor_span_s": round(max(anchors) - min(anchors), 2) if anchors else 0.0,
        "future_anchors": sorted(future, key=lambda r: r["ahead_s"], reverse=True)[:5],
        "future_anchor_count": len(future),
        "anchor_before_created": before_created,
        "anchor_clamp_present": not self_test.get("backwards_moves_anchor", False),
        "self_test": self_test,
        "self_test_passed": bool(self_test.get("passed", False)),
        "wall_epoch_min": WALL_EPOCH_MIN,
        "injected_epoch_max": INJECTED_EPOCH_MAX,
        "future_anchor_eps": FUTURE_ANCHOR_EPS,
    }


# ── Event identity: an event carries an id and its recorder (DEP-025) ──
#
# Research direction 4.1 (``content/systems/distributed-systems-architecture.md``
# §4) measured the event log's identity surface: ``TensionEvent`` had 8 fields,
# no event id and no agent id, and ``event.tick`` is the engine's *event*
# counter, not the agent tick.  ``EquilibriumEngine._tick`` increments once per
# *recorded event* and only inside ``if self._event_log is not None``, so a
# fresh agent's counter is 0 and the same agent ticked 10 times with 8 axes
# records ordinals up to 80.  The dashboard's recent-events feed labelled each
# row ``T<n>``, which reads as the agent tick.
#
# DEP-025 closed the identity gap: the log issues ``event_id`` (0, 1, 2, …,
# never reused), the engine stamps ``agent_id`` / ``agent_tick`` from the
# attribution the agent binds, and ``dropped_before`` reports FIFO eviction.
# ``tick`` is still the event ordinal — the feed reads ``E<n>`` for it.
#
# The self-test measures the *contract* on throwaway agents (behaviour, not
# signatures); ``_event_identity_state`` adds this agent's live numbers so the
# ordinals/agent-tick ratio is the reader's own, not a worked example.

#: Field names that carry an event identity.
EVENT_ID_FIELD_NAMES = ("event_id", "id", "seq", "sequence", "sequence_no")
#: Field names that carry the recording agent's identity.
EVENT_AGENT_ID_FIELD_NAMES = ("agent_id", "agent", "agent_name")
#: Field names that carry the agent tick at record time.
EVENT_AGENT_TICK_FIELD_NAMES = ("agent_tick", "tick_count", "agent_tick_count")

_EVENT_IDENTITY_SELF_TEST_CACHE: dict[str, Any] | None = None


def _fresh_agent(name: str = "identity-probe", *, enable_event_log: bool = False) -> IsonomeAgent:
    """A bare real agent — the fixture the self-test compares against."""
    return IsonomeAgent(
        name=name,
        cognition=CognitionPillar(),
        praxis=PraxisPillar(),
        mneme=MnemePillar(),
        enable_event_log=enable_event_log,
    )


def _event_identity_self_test(refresh: bool = False) -> dict[str, Any]:
    """Measure the event log's identity contract (DEP-025) on throwaway agents.

    Every cell asserts behaviour, not a signature:
    * a fresh agent has no log and its ordinal is 0 (``agent_log_off_by_default``)
      — the log is opt-in (``enable_event_log=True``), not free;
    * 8 feedbacks on 8 axes with *no* agent tick leave the ordinal at 8 while
      ``agent.tick_count`` stays 0 (``ordinal_counts_events``) — so ``event.tick``
      is an event counter;
    * the event carries ``event_id`` (0…7, monotone), ``agent_id`` (this agent)
      and ``agent_tick`` (0 — no tick yet), so the two are separate fields;
    * two logs still both start at 0: ``event_id`` and the ordinal are local,
      and ``agent_id`` is what tells a merged log's rows apart;
    * a bounded log now reports ``dropped_before`` and the oldest kept id
      equals it.
    """
    global _EVENT_IDENTITY_SELF_TEST_CACHE
    if _EVENT_IDENTITY_SELF_TEST_CACHE is not None and not refresh:
        return _EVENT_IDENTITY_SELF_TEST_CACHE

    from isonome.types import Feedback, Pillar

    res: dict[str, Any] = {}

    # ── a fresh agent: no log, ordinal 0 ──────────────────────────────
    fresh = _fresh_agent()
    res["agent_log_off_by_default"] = bool(
        fresh.engine.event_log is None and int(getattr(fresh.engine, "_tick", 0)) == 0
    )

    # ── ordinal counts events, not ticks; the event carries its recorder ──
    live = _fresh_agent("identity-live", enable_event_log=True)
    axis_ids = sorted(live.engine._axes.keys())
    for i, axis_id in enumerate(axis_ids):
        live.engine.apply_feedback(
            Feedback(
                source=Pillar.COGNITION,
                tension_axis_id=axis_id,
                signal=0.1 if i % 2 == 0 else -0.1,
                reason="event identity self-test",
            )
        )
    events = live.engine.event_log.events()
    res["axes"] = len(axis_ids)
    res["ordinal_after_feedbacks"] = int(live.engine._tick)
    res["agent_tick_after_feedbacks"] = int(live.tick_count)
    res["ordinal_counts_events"] = bool(
        live.engine._tick == len(axis_ids) and live.tick_count == 0 and len(events) == len(axis_ids)
    )
    res["event_fields"] = sorted(events[0].to_dict()) if events else []
    res["has_event_id"] = any(f in res["event_fields"] for f in EVENT_ID_FIELD_NAMES)
    res["has_agent_id"] = any(f in res["event_fields"] for f in EVENT_AGENT_ID_FIELD_NAMES)
    res["has_agent_tick"] = any(
        f in res["event_fields"] for f in EVENT_AGENT_TICK_FIELD_NAMES
    )
    res["event_ids_monotone"] = [e.event_id for e in events] == list(range(len(events)))
    res["agent_id_stamped"] = bool(events) and all(
        e.agent_id == str(live.identity.id) for e in events
    )
    res["agent_ticks_stamped"] = bool(events) and all(e.agent_tick == 0 for e in events)
    res["agent_tick_is_separate"] = bool(
        res["ordinal_after_feedbacks"] == len(events) > 0 and res["agent_ticks_stamped"]
    )

    # ── the ordinal and the id are per log: two agents collide, and the
    #    agent id is what tells them apart ──────────────────────────────
    other = _fresh_agent("identity-other", enable_event_log=True)
    other.engine.apply_feedback(
        Feedback(
            source=Pillar.PRAXIS,
            tension_axis_id=axis_ids[0],
            signal=0.2,
            reason="event identity self-test (second engine)",
        )
    )
    other_events = other.engine.event_log.events()
    mine = {e.tick for e in events}
    theirs = {e.tick for e in other_events}
    res["ordinal_collides_across_engines"] = bool(mine & theirs)
    res["tick_is_global"] = not bool(mine & theirs)
    res["ids_collide_across_logs"] = bool(
        {e.event_id for e in events} & {e.event_id for e in other_events}
    )
    res["agent_ids_distinct"] = bool(
        {e.agent_id for e in events} and {e.agent_id for e in other_events}
        and {e.agent_id for e in events} != {e.agent_id for e in other_events}
    )
    res["attribution_separates_agents"] = bool(
        res["ids_collide_across_logs"] and res["agent_ids_distinct"]
    )

    # ── FIFO eviction reports what it dropped ─────────────────────────
    small = TensionEventLog(max_events=5)
    template = events[0]
    for i in range(8):
        small.record(
            event_type=template.event_type,
            axis_id=template.axis_id,
            source_pillar=template.source_pillar,
            position_before=0.0,
            position_after=0.0,
            delta=0.0,
            confidence=1.0,
            tick=i + 1,
        )
    res["fifo_keeps"] = len(small.events())
    res["fifo_total"] = small.total_events
    res["fifo_dropped_before"] = int(small.dropped_before)
    res["fifo_first_event_id"] = int(small.events()[0].event_id) if small.events() else None
    res["fifo_reports_dropped_before"] = bool(
        res["fifo_keeps"] == 5
        and res["fifo_total"] == 8
        and res["fifo_dropped_before"] == 3
        and res["fifo_first_event_id"] == 3
    )

    res["passed"] = bool(
        res["agent_log_off_by_default"]
        and res["ordinal_counts_events"]
        and res["has_event_id"]
        and res["has_agent_id"]
        and res["has_agent_tick"]
        and res["event_ids_monotone"]
        and res["agent_id_stamped"]
        and res["agent_tick_is_separate"]
        and res["ordinal_collides_across_engines"]
        and res["attribution_separates_agents"]
        and res["fifo_reports_dropped_before"]
    )
    _EVENT_IDENTITY_SELF_TEST_CACHE = res
    return res


def _event_identity_state(agent: Any, el: Any) -> dict[str, Any]:
    """This agent's event-identity numbers + the cached contract self-test.

    ``max_ordinal`` is the engine's event counter, ``agent_tick`` is
    ``agent.tick_count`` — the two the feed must not conflate.  ``dropped_before``
    is read from the log when it reports one (DEP-025) and falls back to
    ``total_events - len(events)`` for a log that predates the property.
    """
    st = _event_identity_self_test()
    events = el.events() if el is not None else []
    live_fields = sorted(events[-1].to_dict()) if events else list(st.get("event_fields") or [])
    ordinals = [int(e.tick) for e in events]
    engine = getattr(agent, "engine", None)
    engine_ordinal = int(getattr(engine, "_tick", 0) or 0)
    max_ordinal = max(ordinals) if ordinals else 0
    agent_tick = int(getattr(agent, "tick_count", 0) or 0)
    total = int(getattr(el, "total_events", 0) or 0) if el is not None else 0
    kept = len(events)
    reported = getattr(el, "dropped_before", None) if el is not None else None
    dropped_before = (
        int(reported) if isinstance(reported, int) else max(0, total - kept)
    )
    last = events[-1] if events else None
    return {
        "fields": live_fields,
        "field_count": len(live_fields),
        "has_event_id": any(f in live_fields for f in EVENT_ID_FIELD_NAMES),
        "has_agent_id": any(f in live_fields for f in EVENT_AGENT_ID_FIELD_NAMES),
        "has_agent_tick": any(f in live_fields for f in EVENT_AGENT_TICK_FIELD_NAMES),
        "tick_is_event_ordinal": True,
        "tick_is_global": bool(st.get("tick_is_global", False)),
        "agent_log_off_by_default": bool(st.get("agent_log_off_by_default", False)),
        "engine_ordinal": engine_ordinal,
        "max_ordinal": max_ordinal,
        "agent_tick": agent_tick,
        "ordinal_equals_agent_tick": bool(agent_tick and max_ordinal == agent_tick),
        "events_per_tick": round(max_ordinal / agent_tick, 2) if agent_tick else None,
        "total_events": total,
        "kept": kept,
        "max_events": int(getattr(el, "max_events", 0) or 0) if el is not None else 0,
        "dropped_before": dropped_before,
        "dropped_before_reported_by_log": isinstance(reported, int),
        "first_event_id": int(events[0].event_id) if events and events[0].event_id is not None else None,
        "last_event_id": int(last.event_id) if last is not None and last.event_id is not None else None,
        "last_event_agent_tick": int(last.agent_tick) if last is not None and last.agent_tick is not None else None,
        "last_event_has_agent": bool(last is not None and last.agent_id),
        "self_test": st,
        "passed": bool(st.get("passed", False)),
    }



# ── Safety envelope: boundedness by the clamp (direction 6, DEP-018) ──

#: |position| at/above this counts as sitting on the clamp wall.
CLAMP_WALL_EPS = 1e-9


class SafetyEnvelopeProbe:
    """Dashboard-side observer of the clamp that bounds every tension axis.

    ``TensionAxis.adjust`` is ``p ← clip(p + (1-d)·s·c)``: a saturating
    integrator with no restoring term.  When this panel was written the event
    log had no CLIPPED member, so boundedness — the one safety property the
    open-loop map actually has (research direction 6) — was invisible in the
    payload.  iter-044 (DEP-019) added ``TensionEventType.CLIPPED`` and the
    read-only ``EnvelopeAudit``; this probe still counts bindings itself, at
    the single feedback-step choke point (``_step_axis``, iter-043), and
    samples wall occupancy once per tick, so its numbers are independent of
    the framework telemetry and survive a log that is disabled or evicted.

    The counts are a *dashboard-side observation*, not framework telemetry. The
    configured base damping is snapshotted at construction, before any tick, so
    a stored ``axis.damping`` that drifts from it is visible as a DEP-018 latch
    (the effective damping leaking back into the static field, fixed in
    iter-043).
    """

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.ticks = 0
        self.steps: dict[str, int] = {}
        self.bindings: dict[str, int] = {}
        self.wall_ticks: dict[str, int] = {}
        self.base_damping: dict[str, float] = {
            axis_id: float(axis.damping) for axis_id, axis in engine._axes.items()
        }
        self._install(engine)

    def _install(self, engine: Any) -> None:
        original = engine._step_axis
        probe = self

        def observed(axis: Any, delta: float) -> Any:
            out = original(axis, delta)
            ad = engine._adaptive_damping
            eff = ad.effective_damping(axis.id) if ad is not None else axis.damping
            candidate = axis.position + delta * (1.0 - eff)
            lo, hi = axis.clip
            probe.steps[axis.id] = probe.steps.get(axis.id, 0) + 1
            if candidate < lo or candidate > hi:
                probe.bindings[axis.id] = probe.bindings.get(axis.id, 0) + 1
            return out

        engine._step_axis = observed

    def sample_tick(self) -> None:
        """Count this tick and how many axes sit on the ±1 wall."""
        self.ticks += 1
        for axis_id, axis in self.engine._axes.items():
            if abs(axis.position) >= 1.0 - CLAMP_WALL_EPS:
                self.wall_ticks[axis_id] = self.wall_ticks.get(axis_id, 0) + 1


def _safety_envelope_state(agent: IsonomeAgent) -> dict[str, Any] | None:
    """Boundedness view (direction 6 / DEP-018) over the agent's engine.

    Reports what the clamp *does* (binding rate, wall occupancy) and what it
    does not do (there is no CLIPPED event type; a clamped step is not logged as
    clamped, and the clamp is the only bound). Also carries the DEP-018
    regression check: stored ``axis.damping`` must equal the configured base —
    the pre-iter-043 latch overwrote the static field with the boosted
    effective damping.
    """
    engine = getattr(agent, "engine", None)
    if engine is None:
        return None
    probe = getattr(agent, "_dashboard_safety_probe", None)
    ad = engine.adaptive_damping
    rows: list[dict[str, Any]] = []
    total_steps = 0
    total_bindings = 0
    occupancies: list[float] = []
    for axis_id, axis in engine._axes.items():
        eff = ad.effective_damping(axis_id) if ad is not None else axis.damping
        configured = (
            probe.base_damping.get(axis_id, float(axis.damping))
            if probe is not None
            else float(axis.damping)
        )
        steps = probe.steps.get(axis_id, 0) if probe is not None else 0
        bindings = probe.bindings.get(axis_id, 0) if probe is not None else 0
        ticks = probe.ticks if probe is not None else 0
        wall_ticks = probe.wall_ticks.get(axis_id, 0) if probe is not None else 0
        wall_occupancy = (wall_ticks / ticks) if ticks else None
        rows.append(
            {
                "axis_id": axis_id,
                "pillar": axis.pillar.value,
                "position": round(float(axis.position), 4),
                "on_wall": abs(axis.position) >= 1.0 - CLAMP_WALL_EPS,
                "steps": steps,
                "bindings": bindings,
                "clip_rate": round(bindings / steps, 4) if steps else None,
                "wall_occupancy": round(wall_occupancy, 4) if wall_occupancy is not None else None,
                "base_damping": round(configured, 4),
                "stored_damping": round(float(axis.damping), 4),
                "effective_damping": round(float(eff), 4),
                "damping_boost": round(float(eff) - configured, 4),
                "latch_delta": round(float(axis.damping) - configured, 4),
            }
        )
        total_steps += steps
        total_bindings += bindings
        if wall_occupancy is not None:
            occupancies.append(wall_occupancy)
    latched_axes = [r["axis_id"] for r in rows if abs(r["latch_delta"]) > 1e-6]
    clipped_event = any("CLIP" in member.name for member in TensionEventType)
    return {
        "source": "dashboard SafetyEnvelopeProbe over equilibrium engine (direction 6)",
        "observed": probe is not None,
        "ticks": probe.ticks if probe is not None else 0,
        "steps": total_steps,
        "bindings": total_bindings,
        "clip_rate": round(total_bindings / total_steps, 4) if total_steps else None,
        "wall_occupancy": round(sum(occupancies) / len(occupancies), 4) if occupancies else None,
        "axes_on_wall": [r["axis_id"] for r in rows if r["on_wall"]],
        "clipped_event_type": clipped_event,
        "static_damping_clean": not latched_axes,
        "latched_axes": latched_axes,
        "max_boost": round(max((r["damping_boost"] for r in rows), default=0.0), 4),
        "axes": rows,
        "filter": _safety_filter_state(agent),
    }


#: |position| within this of a band bound counts as sitting on the band edge.
BAND_EDGE_EPS = 1e-6
#: Minimum (max - min) count spread, as a fraction of the mean per-axis count,
#: before the damping rank correlation is reported.  Below this the counts are a
#: ceiling artifact (a saturated filter), not a ranking.
RHO_MIN_COUNT_SPREAD = 0.05


def _safety_filter_state(agent: IsonomeAgent) -> dict[str, Any] | None:
    """Band-filter view (DEP-020 P3 / iter-045) over the agent's engine.

    The band filter (``TensionSafetyFilter``) is **default off**: an agent or
    ``LiveAgent`` only has one if something called ``attach_safety_filter`` or
    passed ``safety_filter=`` / ``enable_safety_filter=True`` to the engine.
    So ``attached == False`` is the normal reading, not a failure.  When one is
    attached this reports the configuration (band, mode), the engine's own
    counters (``filter_steps`` / ``filter_interventions`` — the same ones the
    ``FILTERED`` event log refers to) and, per axis, the band intersected with
    ``axis.clip`` as ``band_bounds`` computes it, whether the current position
    is inside it, and how far the position sits from the nearer bound.

    Per-axis attribution (iteration-046): the engine keeps the project/reject
    split (``filter_projected`` / ``filter_rejected``, summing to
    ``filter_interventions``) and ``filter_interventions_by_axis`` (keys in
    first-hit order).  That surface is reported here as-is, together with the
    tie-averaged Spearman rho between ``axis.damping`` and the per-axis
    intervention count (exact permutation p over the n! orderings, n <= 8).
    The rho is a *rank* statistic only: iteration-048 measured rho -0.952..-1.000
    across four band/drive cells while the aggregate rate moved 13.33% -> 11.45%
    with the band, so the ordering is not a rate predictor.  When any axis has
    a zero count the rho is withheld (zero ties are not a ranking).

    Read-only: nothing here calls ``filter()`` or advances any counter.
    """
    engine = getattr(agent, "engine", None)
    if engine is None:
        return None
    sf = getattr(engine, "safety_filter", None)
    steps = int(getattr(engine, "filter_steps", 0))
    interventions = int(getattr(engine, "filter_interventions", 0))
    projected = int(getattr(engine, "filter_projected", 0))
    rejected = int(getattr(engine, "filter_rejected", 0))
    raw_by_axis = getattr(engine, "filter_interventions_by_axis", None) or {}
    by_axis = {str(k): int(v) for k, v in raw_by_axis.items()}
    filtered_event = any("FILTER" in member.name for member in TensionEventType)
    rows: list[dict[str, Any]] = []
    out_of_band: list[str] = []
    on_edge: list[str] = []
    clip_limited: list[str] = []
    if sf is not None:
        for axis_id, axis in engine._axes.items():
            lo, hi = sf.band_bounds(axis)
            clip_lo, clip_hi = axis.clip
            limited = (axis.default_position - sf.band) < clip_lo - 1e-12 or (
                axis.default_position + sf.band
            ) > clip_hi + 1e-12
            pos = float(axis.position)
            margin = min(pos - lo, hi - pos)
            in_band = lo <= pos <= hi
            edge = abs(margin) <= BAND_EDGE_EPS
            count = by_axis.get(axis_id, 0)
            rows.append(
                {
                    "axis_id": axis_id,
                    "pillar": axis.pillar.value,
                    "position": round(pos, 4),
                    "default_position": round(float(axis.default_position), 4),
                    "band_low": round(float(lo), 4),
                    "band_high": round(float(hi), 4),
                    "in_band": bool(in_band),
                    "edge_margin": round(float(margin), 4),
                    "on_band_edge": bool(edge),
                    "clip_limited": bool(limited),
                    "damping": round(float(axis.damping), 4),
                    "interventions": count,
                    "intervention_share": (
                        round(count / interventions, 4) if interventions else None
                    ),
                }
            )
            if not in_band:
                out_of_band.append(axis_id)
            if edge:
                on_edge.append(axis_id)
            if limited:
                clip_limited.append(axis_id)
    return {
        "source": "engine.safety_filter + filter_steps/filter_interventions (iteration-045)",
        "attached": sf is not None,
        "band": float(sf.band) if sf is not None else None,
        "mode": sf.mode if sf is not None else None,
        "steps": steps,
        "interventions": interventions,
        "intervention_rate": round(interventions / steps, 4) if steps else None,
        "filtered_event_type": filtered_event,
        "axes_out_of_band": out_of_band,
        "axes_on_band_edge": on_edge,
        "clip_limited_axes": clip_limited,
        "attribution": _filter_attribution(
            engine, steps=steps, interventions=interventions, projected=projected, rejected=rejected
        ),
        "axes": rows,
    }


def _filter_attribution(
    engine: Any,
    *,
    steps: int,
    interventions: int,
    projected: int,
    rejected: int,
) -> dict[str, Any]:
    """Per-axis band-filter attribution (iteration-046) + damping rank check.

    Labels kept honest: ``avg_steps_per_axis`` is ``steps / n_axes`` — the
    engine counts axis-steps, not per-axis steps, so a per-axis *rate* is an
    estimate (and on the live fixture, which sends 1-3 random-axis feedbacks
    per tick, the true per-axis denominators are not even equal).  ``counts``
    and ``share`` are exact.  ``damping_rho`` is the tie-averaged Spearman
    between axis damping and per-axis count, with the exact permutation p; it
    is withheld unless every axis has at least one intervention, because a
    cluster of zeros is not a ranking, and when the count spread is under
    ``RHO_MIN_COUNT_SPREAD`` of the mean (a saturated filter leaves a handful
    of hits between top and bottom).  Rank transfers, level does not.
    """
    axes = getattr(engine, "_axes", {}) or {}
    n_axes = len(axes)
    by_axis = {
        str(k): int(v)
        for k, v in (getattr(engine, "filter_interventions_by_axis", None) or {}).items()
    }
    counts = [by_axis.get(str(axis_id), 0) for axis_id in axes]
    dampings = [float(axes[axis_id].damping) for axis_id in axes]
    hit_axes = [str(a) for a in by_axis if by_axis[str(a)] > 0]

    rho: float | None = None
    p_value: float | None = None
    if interventions <= 0:
        rho_reason = "no_interventions"
    elif n_axes < 3:
        rho_reason = "too_few_axes"
    elif any(c == 0 for c in counts):
        rho_reason = f"zero_count_axes ({sum(1 for c in counts if c == 0)}/{n_axes} at 0)"
    else:
        mean_count = sum(counts) / len(counts)
        spread = max(counts) - min(counts)
        if spread < RHO_MIN_COUNT_SPREAD * mean_count:
            # A saturated filter (e.g. 99.4% of steps) leaves a handful of hits
            # between the top and bottom count; the rho would be an artifact.
            rho_reason = (
                f"narrow_count_spread (max-min {spread} < {int(RHO_MIN_COUNT_SPREAD * 100)}% of mean {mean_count:.0f})"
            )
        else:
            rho = spearman(dampings, counts)
            if rho is not None:
                p_value = permutation_p(dampings, counts)
            rho_reason = None

    return {
        "source": "engine.filter_interventions_by_axis / filter_projected / filter_rejected (iteration-046)",
        "projected": projected,
        "rejected": rejected,
        "split_sums_to_interventions": (projected + rejected) == interventions,
        "axes_intervened": len(hit_axes),
        "n_axes": n_axes,
        "avg_steps_per_axis": round(steps / n_axes, 2) if n_axes else None,
        "counts": by_axis,
        "first_hit_order": list(by_axis.keys()),
        "damping_rho": round(rho, 4) if rho is not None else None,
        "damping_rho_p": round(p_value, 5) if p_value is not None else None,
        "damping_rho_reason": rho_reason,
        "rho_is_rank_only": True,
    }


# ── Authority: what a delegation can carry (topic 2.4, DEP-038..040) ─────
#
# The research (content/multi-agent/adaptive-bitmask-capability.md) measured
# three things about the delegation channel that no panel showed:
#
#   DEP-038  the reachable set — which (tool, risk) cells can be delegated at
#            all.  Two scalar gates sit in series: phase 1 blocks risk/4 > tau
#            (tau = 0.5 + 0.5 * autonomy_safety) and phase 1.7 delegates only
#            risk >= threshold, so at the default profile the set is EMPTY.
#   DEP-039  the record describes the decision procedure, not the grant:
#            12 fields, 0 naming the tool / sink / expiry / depth.
#   DEP-040  the threshold adapts on outcomes whose scope it never reads
#            (20 successes at a risk class the gate never delegates move it).
#
# Everything here is a read: the reachable set is computed by calling the
# gate's own check() on a shallow shadow (record list replaced) so the live
# gate's counters and records do not move; the roster and the grant-field
# counts are static facts read once and cached.
#
# The reachable-set arithmetic is the dashboard's *prediction*; the framework's
# probe (examples/authority_bitmask_probe.py cells F/G) is the measurement.
# tests/dashboard/test_authority_viz.py pins them against each other.

_AUTHORITY_CACHE: dict[str, Any] | None = None


def _authority_static() -> dict[str, Any]:
    """Static facts about the authority surface (roster + grant fields)."""
    global _AUTHORITY_CACHE
    if _AUTHORITY_CACHE is not None:
        return _AUTHORITY_CACHE
    import dataclasses as _dc
    import re as _re

    import isonome.cognition.reasoning as _reasoning
    import isonome.praxis.delegation as _deleg

    rsrc = Path(_reasoning.__file__).read_text()
    start = rsrc.index("def _infer_tool")
    end = rsrc.index("def _collapse_into_plans")
    tools = sorted(set(_re.findall(r'return "([a-z_]+)"', rsrc[start:end])))

    dsrc = Path(_deleg.__file__).read_text()
    fields = [f.name for f in _dc.fields(_deleg.DelegationRecord)]
    grant = [
        f for f in fields
        if _re.search(r"(tool|param|sink|scope|expir|depth|delegator|holder|capab|allow|object)", f)
    ]
    procedure = [
        f for f in fields
        if _re.search(r"(ece|bias|mode|reason|weak|escalat|decision)", f)
    ]
    adapt = dsrc[dsrc.index("def _adapt_threshold"): dsrc.index("def delegation_accuracy")]
    _AUTHORITY_CACHE = {
        "tools": tools,
        "tool_count": len(tools),
        "risk_classes": 5,
        "grid_cells": len(tools) * 5,
        "record_fields": len(fields),
        "grant_fields": grant,
        "grant_field_count": len(grant),
        "decision_field_count": len(procedure),
        "depth_tokens": len(_re.findall(r"\\bdepth\\b", dsrc)),
        "adapt_reads_outcome_scope": any(
            tok in adapt for tok in ("action_risk", "delegated_mode", "action_id", "tool")
        ),
    }
    return _AUTHORITY_CACHE


def _authority_state(agent: IsonomeAgent, gate: Any) -> dict[str, Any]:
    """Read-only authority picture for one agent: reachable set + grant coverage."""
    import copy as _copy

    facts = _authority_static()
    static_flags = {
        "dep038": True,
        "dep039": facts["grant_field_count"] == 0,
        "dep040": not facts["adapt_reads_outcome_scope"],
    }
    out: dict[str, Any] = {
        "available": False,
        "roster": facts["tools"],
        "flags": static_flags,
        **facts,
    }
    if gate is None or not hasattr(gate, "check"):
        return out
    try:
        engine = agent.engine
        profile = {}
        if engine is not None:
            profile = dict(engine.get_behavior_profile())
        autonomy = float(profile.get("autonomy_safety", 0.0))
        tau = 0.5 + 0.5 * autonomy

        shadow = _copy.copy(gate)
        shadow._records = []
        by_risk: dict[str, str] = {}
        for r in range(5):
            try:
                action = Action(description="authority probe", tool_name="probe",
                                risk=ActionRisk(r))
                decision = shadow.check(action)
                delegates = getattr(decision, "name", "") == "DELEGATE"
            except Exception:
                delegates = False
            if (r / 4.0) > tau:
                by_risk[str(r)] = "BLOCKED_RISK_GATE"
            elif delegates:
                by_risk[str(r)] = "DELEGATED"
            else:
                by_risk[str(r)] = "EXECUTE"

        reachable = [int(r) for r, v in by_risk.items() if v == "DELEGATED"]
        records = list(getattr(gate, "records", ()) or ())
        out.update({
            "available": True,
            "autonomy_safety": round(autonomy, 4),
            "tau": round(tau, 4),
            "mode": gate.compute_mode().name if hasattr(gate, "compute_mode") else "UNKNOWN",
            "by_risk": by_risk,
            "reachable_risk_classes": reachable,
            "reachable_cells": len(reachable) * facts["tool_count"],
            "records": len(records),
            "records_with_tool": sum(1 for rec in records if getattr(rec, "tool_name", "")),
            "flags": {
                "dep038": len(reachable) == 0,
                "dep039": facts["grant_field_count"] == 0,
                "dep040": not facts["adapt_reads_outcome_scope"],
            },
        })
    except Exception:
        pass
    return out


# ── Credit assignment · report identity (DEP-041 resolved, DEP-042/043 open) ──
#
# Direction 10 (temporal credit assignment) measured what one execution outcome
# credits, at which tick, how many times and against which prediction.
#
#   DEP-041  RESOLVED (iteration-055): ExecutionReport.report_id is the
#            orchestrator batch ordinal and the agent stamps
#            _last_consumed_report_id after mechanisms 1-3, so an idle tick
#            credits nothing.  This panel re-measures that: it keeps the last
#            observed counters per agent and attributes the deltas to the tick
#            whose consumed id moved (on_consume) or to ticks after it (idle).
#            One credit -> idle credits 0 -> multiplier 1.0 = "one outcome, one
#            credit".  report_id == 0 (no identity) is the legacy path and
#            will show idle credits > 0.
#   DEP-042  OPEN: the calibrator's "prediction" is the outcome —
#            record(success_rate, True) and calibrate(success_rate,
#            success_rate >= 0.8).  This panel shows the last write the
#            calibrator received (new (pred, outcome) pairs this tick) and
#            flags the two tell-tale shapes: the same predicted value written
#            with both outcomes in one tick (all-failing batch: (0.0, True) and
#            (0.0, False)), and outcomes that are just the prediction
#            thresholded at 0.8.  ``cold_start`` = total_predictions == 0: the
#            recording gate is ``total_predictions > 0`` so a cold calibrator
#            is starved while its defaults drift.
#   DEP-043  OPEN: adaptive damping and the feedback cooldown are clocked by
#            feedback events, not ticks.  ``silent_boosted_ticks`` counts
#            ticks that advanced with no new feedback while some axis was
#            still boosted: DEP-043 claims that number can be large ("50
#            silent ticks leave damping at 0.95").
#
# Every number here is read from state or from a delta this module records
# itself; nothing asserts a formula.  Measured counterpart:
# examples/credit_assignment_probe.py cells B/E/F/G (credit assignment) and
# tests/dashboard/test_credit_viz.py pins the two against each other.

_CREDIT_LEDGER: dict[str, dict[str, Any]] = {}
_CREDIT_CHANNELS = ("default_adjustments", "calibrator_records", "task_type_observations")
_DEP042_THRESHOLD = 0.8  # reasoning.calibrate(pred, pred >= 0.8)


def _calibrator_of(agent: IsonomeAgent) -> Any:
    cog = getattr(agent, "cognition", None)
    reasoning = getattr(cog, "reasoning", None) if cog is not None else None
    return getattr(reasoning, "calibrator", None) if reasoning is not None else None


def _credit_counters(agent: IsonomeAgent) -> dict[str, int | None]:
    """The three credit channels, counted.  None = not observable."""
    engine = agent.engine
    out: dict[str, int | None] = {ch: None for ch in _CREDIT_CHANNELS}

    log = engine.event_log
    if log is not None:
        try:
            out["default_adjustments"] = int(
                log.count_by_type().get(TensionEventType.DEFAULT_ADJUSTED, 0)
            )
        except Exception:
            pass

    cal = _calibrator_of(agent)
    if cal is not None:
        out["calibrator_records"] = int(getattr(cal, "total_predictions", 0))

    try:
        tth = agent.task_type_homeostasis
        out["task_type_observations"] = int(
            sum(p.total_observations for p in tth._profiles.values())
        )
    except Exception:
        pass

    return out


def _credit_damping(agent: IsonomeAgent) -> tuple[int, float]:
    """(boosted axes, max effective-minus-base damping) — DEP-043 clock read."""
    ad = agent.engine.adaptive_damping
    if ad is None:
        return 0, 0.0
    boosted = 0
    worst = 0.0
    try:
        for axis_id, eff in ad.all_effective_dampings().items():
            axis_obj = agent.engine._axes.get(axis_id)
            base = axis_obj.damping if axis_obj is not None else eff
            delta = float(eff) - float(base)
            if delta > 1e-9:
                boosted += 1
            worst = max(worst, delta)
    except Exception:
        pass
    return boosted, worst


def _credit_state(agent: IsonomeAgent) -> dict[str, Any]:
    """Read-only credit ledger for one agent (see the DEP-041..043 block above)."""
    praxis = getattr(agent, "praxis", None)
    report = getattr(praxis, "last_report", None) if praxis is not None else None
    report_id = int(getattr(report, "report_id", 0) or 0) if report is not None else 0
    consumed_id = int(getattr(agent, "_last_consumed_report_id", 0) or 0)
    counters = _credit_counters(agent)
    tick = int(getattr(agent, "_tick_count", 0))
    feedback_count = int(getattr(agent.engine, "_feedback_count", 0) or 0)

    key = str(agent.identity.id)
    led = _CREDIT_LEDGER.get(key)
    if led is None:
        led = {
            "tick": None,
            "prev": None,
            "consumed": 0,
            "on_consume": None,
            "idle_ticks": 0,
            "idle_credits": {ch: 0 for ch in _CREDIT_CHANNELS},
            "prev_feedback": None,
            "silent_boosted_ticks": 0,
            "last_write": [],
        }
        _CREDIT_LEDGER[key] = led

    # DEP-043 clock: a boosted axis across a tick that brought no feedback.
    boosted_axes, max_damping_delta = _credit_damping(agent)
    if led["tick"] != tick:
        if (
            led["prev_feedback"] is not None
            and feedback_count == led["prev_feedback"]
            and boosted_axes > 0
        ):
            gap = tick - led["tick"] if led["tick"] is not None else 1
            led["silent_boosted_ticks"] += max(1, gap)
    # Always refresh: feedback can land between two reads of the same tick.
    led["prev_feedback"] = feedback_count

    if led["tick"] != tick:
        prev = led["prev"]
        delta: dict[str, int | None] = {ch: None for ch in _CREDIT_CHANNELS}
        if prev is not None:
            for ch in _CREDIT_CHANNELS:
                cur, old = counters.get(ch), prev.get(ch)
                if cur is not None and old is not None:
                    delta[ch] = int(cur - old)

        # Calls are not guaranteed one per tick (a poll can be skipped), so a
        # gap is counted as the ticks it spans; the deltas are what was
        # observed over that span.
        elapsed = tick - led["tick"] if led["tick"] is not None else 1
        elapsed = max(1, elapsed)

        if consumed_id and consumed_id != led["consumed"]:
            # The call whose consume stamp moved: the credits belong to this
            # report (DEP-041 makes it exactly one credit tick per report).
            led["consumed"] = consumed_id
            led["on_consume"] = delta
            led["idle_ticks"] = 0
            led["idle_credits"] = {ch: 0 for ch in _CREDIT_CHANNELS}
        elif consumed_id and led["on_consume"] is not None:
            led["idle_ticks"] += elapsed
            for ch in _CREDIT_CHANNELS:
                led["idle_credits"][ch] += int(delta.get(ch) or 0)
        elif report is not None and report_id == 0:
            # No identity (hand-built or legacy report): the agent re-reads it
            # on every tick, so the credits keep landing with no consume stamp
            # to attribute them to — counted as idle credits, which is exactly
            # the DEP-041 defect.
            led["idle_ticks"] += elapsed
            for ch in _CREDIT_CHANNELS:
                led["idle_credits"][ch] += int(delta.get(ch) or 0)

        # DEP-042: the (pred, outcome) pairs this tick wrote to the calibrator.
        cal = _calibrator_of(agent)
        if cal is not None and prev is not None:
            added = (counters.get("calibrator_records") or 0) - (
                prev.get("calibrator_records") or 0
            )
            if added > 0:
                pairs = list(getattr(cal, "_predictions", ()) or ())
                led["last_write"] = [
                    [round(float(p), 4), bool(o)] for p, o in pairs[-added:]
                ]
        led["prev"] = dict(counters)

    led["tick"] = tick

    on_consume = led["on_consume"]
    idle_credits = led["idle_credits"]
    multiplier = None
    if on_consume:
        ratios = [
            (on_consume[ch] + idle_credits[ch]) / on_consume[ch]
            for ch in _CREDIT_CHANNELS
            if on_consume.get(ch)
        ]
        if ratios:
            multiplier = round(max(ratios), 6)

    idle_per_tick = {
        ch: (round(idle_credits[ch] / led["idle_ticks"], 6) if led["idle_ticks"] else 0.0)
        for ch in _CREDIT_CHANNELS
    }

    # DEP-042 label shape, from the last write only.
    write = led["last_write"]
    by_pred: dict[float, set[bool]] = {}
    for pred, outcome in write:
        by_pred.setdefault(pred, set()).add(bool(outcome))
    conflict = any(len(v) > 1 for v in by_pred.values())
    derived = sum(
        1 for pred, outcome in write if bool(outcome) == (pred >= _DEP042_THRESHOLD)
    )
    all_true = bool(write) and all(outcome for _, outcome in write)
    cal = _calibrator_of(agent)
    total_predictions = int(getattr(cal, "total_predictions", 0)) if cal is not None else 0

    cooldown = getattr(agent.engine, "feedback_cooldown", None)

    flags = {
        "dep041": any(idle_credits[ch] > 0 for ch in _CREDIT_CHANNELS),
        "dep042": bool(conflict or derived or (cal is not None and total_predictions == 0)),
        "dep043": led["silent_boosted_ticks"] > 0,
    }

    return {
        "available": True,
        "report": (
            {
                "id": report_id,
                "actions_total": int(getattr(report, "actions_total", 0) or 0),
                "success_rate": round(float(getattr(report, "success_rate", 0.0) or 0.0), 4),
                "actions_failed": int(getattr(report, "actions_failed", 0) or 0),
            }
            if report is not None
            else None
        ),
        "consumed_id": consumed_id,
        "consumed": bool(consumed_id) and report_id == consumed_id,
        # Attribution survives only if this ledger was reading when the
        # consume stamp moved: a dashboard opened after the batch sees
        # consumed_id set and an all-None delta, and the credit tick is gone.
        "attributed": on_consume is not None
        and any(v is not None for v in on_consume.values()),
        "counters": dict(counters),
        "on_consume": on_consume,
        "idle": {
            "ticks": led["idle_ticks"],
            "credits": {ch: int(idle_credits[ch]) for ch in _CREDIT_CHANNELS},
            "per_tick": idle_per_tick,
        },
        "credit_multiplier": multiplier,
        "calibrator": {
            "total_predictions": total_predictions,
            "cold_start": cal is not None and total_predictions == 0,
            "last_write": write,
            "conflict": conflict,
            "derived_labels": derived,
            "all_true": all_true,
        },
        "clocks": {
            "tick": tick,
            "feedback": feedback_count,
            "boosted_axes": boosted_axes,
            "max_damping_delta": round(max_damping_delta, 4),
            "silent_boosted_ticks": led["silent_boosted_ticks"],
            "cooldown_enabled": cooldown is not None,
        },
        "flags": flags,
    }


# ── SDK surface · install closure (topic 3.1 / DEP-044..047) ─────
#
# DEP-044 (the declared install imports every public module) was resolved in
# iteration-056 by declaring numpy and moving torch off module scope.  This
# block measures the same claim from the AST instead of a subprocess: every
# public module's module-scope third-party imports, plus everything it
# transitively reaches inside `isonome`, against `[project].dependencies`.
# Three buckets keep it honest — `guarded` (inside try:) and `type_only`
# (inside `if TYPE_CHECKING:`) never block, `deferred` (inside a function) is
# the lazy-import shape the fix used.  The flags are the three DEPs still open
# after DEP-044 (045 scaffold urdf, 046 layers_dir/entry points, 047 version
# skew / stability docs / CI).  Static, read-only, cached per process root.

_SDK_SURFACE_CACHE: dict[str, dict[str, Any]] = {}


def _sdk_surface_state(refresh: bool = False) -> dict[str, Any]:
    """Cached static SDK-surface measurement of the project root."""
    key = str(_PROJECT_ROOT)
    if not refresh and key in _SDK_SURFACE_CACHE:
        return _SDK_SURFACE_CACHE[key]
    try:
        from dashboard.sdk_surface import analyze
    except ImportError:  # imported as a top-level module (server.py on sys.path)
        from sdk_surface import analyze  # type: ignore[no-redef]
    res = analyze(_PROJECT_ROOT)
    _SDK_SURFACE_CACHE[key] = res
    return res


# ── CLI surface · developer front door (topic 4.3, DEP-052..055) ──
#
# Research topic 4.3 measured the `isonome` command line as a contract: 8 leaf
# commands / 9 args / 27 options, 7 args + 8 options undocumented, 0 examples,
# 3 of 8 commands emit JSON on stdout with no --json flag, 5 failure kinds share
# exit code 1, completion comes from one script for four shells and `python -m`
# emits an invalid env-var name, and no plugin group exists while a stale
# isonome.egg-info shadows the installed dist.  Iteration-060 resolved DEP-052
# (an eager root `--version` callback, `__version__` == pyproject, an exit-code
# epilog + docs URL, a README CLI section from the live tree).  The remaining
# flags are DEP-053 (no declared machine channel), DEP-054 (help is not the
# contract: undocumented params, no examples, a `ros2 | mqtt | serial | http`
# choice set on a plain str) and DEP-055 (no entry-point group; egg-info
# 0.1.0 still shadows 0.2.0 on repo-first sys.path).
#
# Static, read-only, cached per process root (dashboard/cli_surface.py).

_CLI_SURFACE_CACHE: dict[str, dict[str, Any]] = {}


def _cli_surface_state(refresh: bool = False) -> dict[str, Any]:
    """Cached static CLI-surface measurement of the project root."""
    key = str(_PROJECT_ROOT)
    if not refresh and key in _CLI_SURFACE_CACHE:
        return _CLI_SURFACE_CACHE[key]
    try:
        from dashboard.cli_surface import analyze as analyze_cli
    except ImportError:  # imported as a top-level module (server.py on sys.path)
        from cli_surface import analyze as analyze_cli  # type: ignore[no-redef]
    res = analyze_cli(_PROJECT_ROOT)
    _CLI_SURFACE_CACHE[key] = res
    return res


# ── Calibration cache TTL · wall clock (DEP-059 / iteration-063) ─────────
#
# The cache TTL is measured on a persisted wall clock (measured_at, epoch) --
# the field iteration-063 added after direction 12 measured that a serialized
# time.monotonic() stamp reports a negative age after a reboot and never
# expires.  The panel is the static twin of examples/cache_coherence_probe.py
# --cell H: AST reads of the two entry dataclasses (defaults, to_dict keys,
# is_expired_at, injectable now=) plus a temporary round-trip that never
# sleeps.  flags["dep059"] fires when either side stops agreeing.

_CACHE_TTL_CACHE: dict[str, dict[str, Any]] = {}


def _cache_ttl_state(refresh: bool = False) -> dict[str, Any]:
    """Cached static+round-trip measurement of the cache TTL contract."""
    key = str(_PROJECT_ROOT)
    if not refresh and key in _CACHE_TTL_CACHE:
        return _CACHE_TTL_CACHE[key]
    try:
        from dashboard.cache_ttl import analyze as analyze_cache_ttl
    except ImportError:  # imported as a top-level module (server.py on sys.path)
        from cache_ttl import analyze as analyze_cache_ttl  # type: ignore[no-redef]
    res = analyze_cache_ttl(_PROJECT_ROOT)
    _CACHE_TTL_CACHE[key] = res
    return res


# ── Calibration · retention window (DEP-060 / DEP-061, iteration-066) ──
#
# DEP-060 (resolved, iteration-066): the confidence calibrator has two
# stores.  `_bins` is the lifetime histogram; `_predictions` is the last
# `window_size` outcomes and is the authority channel — `compute_ece(
# window=True)` / `compute_bias(window=True)` score it, `n_eff` is its size,
# and `DelegationGate` guards and decides on that clock.  The dashboard
# panel is the static twin of `examples/calibrator_retention_probe.py`
# cells A_window / D / G: `dashboard/calibrator_window.py` measures the same
# contract a second way, and this function also reports what the *live*
# agent's calibrators currently hold.
#
# The live block reads both calibrators the dashboard wires: the reasoning
# calibrator (the CALIBRATION gauge's source) and, when a delegation gate is
# attached, the gate's own calibrator (the metacognition probe's).  They are
# two different objects in the live demo agent — the gauge and the gate are
# not reading the same stream.

_CALIBRATOR_WINDOW_CACHE: dict[str, dict[str, Any]] = {}


def _calibrator_window_state(refresh: bool = False) -> dict[str, Any]:
    """Cached static+behavioural twin of the retention-window contract."""
    key = str(_PROJECT_ROOT)
    if not refresh and key in _CALIBRATOR_WINDOW_CACHE:
        return _CALIBRATOR_WINDOW_CACHE[key]
    try:
        from dashboard.calibrator_window import analyze as analyze_calibrator_window
    except ImportError:  # imported as a top-level module (server.py on sys.path)
        from calibrator_window import analyze as analyze_calibrator_window  # type: ignore[no-redef]
    res = analyze_calibrator_window(_PROJECT_ROOT)
    _CALIBRATOR_WINDOW_CACHE[key] = res
    return res


def _calibrator_window_live(cal: Any) -> dict[str, Any] | None:
    """One calibrator's window-vs-lifetime reading, read-only."""
    if cal is None:
        return None
    try:
        from isonome.praxis.delegation import DelegationGate
    except Exception:  # noqa: BLE001
        return None
    out: dict[str, Any] = {
        "total_predictions": int(getattr(cal, "total_predictions", 0) or 0),
        "n_eff": int(getattr(cal, "n_eff", 0) or 0),
        "window_size": int(getattr(cal, "window_size", 0) or 0),
        "drift_threshold": round(float(getattr(cal, "drift_threshold", 0.0) or 0.0), 4),
    }
    try:
        out["lifetime_ece"] = round(float(cal.compute_ece()), 6)
        out["window_ece"] = round(float(cal.compute_ece(window=True)), 6)
        out["lifetime_bias"] = round(float(cal.compute_bias()), 6)
        out["window_bias"] = round(float(cal.compute_bias(window=True)), 6)
    except Exception:  # noqa: BLE001
        out["error"] = "windowed estimator not callable"
    try:
        state = cal.calibration_state(window=True)
        out["window_overconfident"] = bool(state.get("overconfident"))
        out["window_underconfident"] = bool(state.get("underconfident"))
    except Exception:  # noqa: BLE001
        out["window_overconfident"] = bool(getattr(cal, "is_overconfident", False))
        out["window_underconfident"] = bool(getattr(cal, "is_underconfident", False))
    try:
        out["mode"] = DelegationGate(calibrator=cal).compute_calibration_mode().name
    except Exception:  # noqa: BLE001
        out["mode"] = "UNKNOWN"
    return out


def _calibrator_window_state_for(agent: Any, gate: Any = None) -> dict[str, Any]:
    """The panel's payload: cached static twin + this tick's live reads."""
    static = _calibrator_window_state()
    reasoning_cal = getattr(
        getattr(getattr(agent, "cognition", None), "reasoning", None), "calibrator", None
    )
    gate_cal = getattr(gate, "_calibrator", None) if gate is not None else None
    live = {
        "reasoning": _calibrator_window_live(reasoning_cal),
        "gate": _calibrator_window_live(gate_cal),
        "same_calibrator": bool(gate_cal is not None and gate_cal is reasoning_cal),
    }
    return {
        "available": bool(static.get("available")),
        "static": static,
        "live": live,
        "flags": static.get("flags", {}),
        "contract": static.get("contract", {}),
        "contract_held": static.get("contract_held", 0),
        "contract_total": static.get("contract_total", 0),
    }


# ── Tool surface · declaration (DEP-062 / iteration-067) ──
#
# The dashboard's read of the tool declaration: seven ToolSpecs, one typed
# input schema (ToolArgs), annotations, digests, and the `tools/list` view
# sorted by name.  `dashboard/tool_surface.py` is the static twin of
# `examples/mcp_surface_probe.py` cell I and an AST read of `praxis/tools.py`
# plus the two places the declaration has to stop: `Action` (still 12 fields,
# bare `tool_name: str`) and `execute_batch` (still ONE executor_fn, no
# handler map).  The panel reports the five open follow-ups as open, not as
# failures: DEP-062 P0 is the declaration only.

_TOOL_SURFACE_CACHE: dict[str, dict[str, Any]] = {}


def _tool_surface_state(refresh: bool = False) -> dict[str, Any]:
    """Cached static+behavioural twin of the tool-declaration contract."""
    key = str(_PROJECT_ROOT)
    if not refresh and key in _TOOL_SURFACE_CACHE:
        return _TOOL_SURFACE_CACHE[key]
    try:
        from dashboard.tool_surface import analyze as analyze_tool_surface
    except ImportError:  # imported as a top-level module (server.py on sys.path)
        from tool_surface import analyze as analyze_tool_surface  # type: ignore[no-redef]
    res = analyze_tool_surface(_PROJECT_ROOT)
    _TOOL_SURFACE_CACHE[key] = res
    return res


def _tool_surface_live(agent: Any) -> dict[str, Any] | None:
    """What the live agent's praxis pillar serves from its `tools/list`."""
    pillar = getattr(agent, "praxis", None)
    if pillar is None:
        return None
    try:
        rows = pillar.tools_list()
    except Exception:  # noqa: BLE001
        return None
    names = [row.get("name") for row in rows if isinstance(row, dict)]
    return {
        "tool_count": len(rows),
        "names": names,
        "names_match": sorted(n for n in names if isinstance(n, str))
        == sorted(
            (
                "analyze",
                "execute",
                "fetch",
                "report",
                "search",
                "validate",
                "write",
            )
        ),
        "catalog_size": len(getattr(pillar, "tool_catalog", ()) or ()),
    }


def _tool_surface_state_for(agent: Any) -> dict[str, Any]:
    """The panel's payload: cached static twin + this tick's live read."""
    static = _tool_surface_state()
    return {
        "available": bool(static.get("available")),
        "static": static,
        "live": {"praxis": _tool_surface_live(agent)},
        "flags": static.get("flags", {}),
        "contract": static.get("contract", {}),
        "contract_held": static.get("contract_held", 0),
        "contract_total": static.get("contract_total", 0),
        "open_items": static.get("open_items", []),
    }


# ── Tool risk · assigned, not declared (DEP-064) ──
#
# The declaration annotates every tool (5 read-only, write mutating, execute
# destructive) but nothing reads it: the planner sets `risk` from the node's
# confidence (`< 0.2` high, `< 0.4` moderate, else low), so "delete the
# database" at confidence 0.9 imports as tool_name=execute, risk=LOW.
# `dashboard/tool_risk.py` is the static twin of mcp_surface_probe cell F
# (risk ladder + planner rule) and routes the phrase through the real
# reasoning engine at seven confidences.  The defect is reported as a flag,
# not a failure: DEP-064 is open (and DEP-065..067 stay open follow-ups).

_TOOL_RISK_CACHE: dict[str, dict[str, Any]] = {}


def _tool_risk_state(refresh: bool = False) -> dict[str, Any]:
    """Cached static + behavioural twin of the tool-risk seam (DEP-064)."""
    key = str(_PROJECT_ROOT)
    if not refresh and key in _TOOL_RISK_CACHE:
        return _TOOL_RISK_CACHE[key]
    try:
        from dashboard.tool_risk import analyze as analyze_tool_risk
    except ImportError:  # imported as a top-level module (server.py on sys.path)
        from tool_risk import analyze as analyze_tool_risk  # type: ignore[no-redef]
    res = analyze_tool_risk(_PROJECT_ROOT)
    _TOOL_RISK_CACHE[key] = res
    return res


def _tool_risk_live(agent: Any) -> dict[str, Any] | None:
    """The live praxis pillar's declared annotations (read-only)."""
    pillar = getattr(agent, "praxis", None)
    if pillar is None:
        return None
    catalog = getattr(pillar, "tool_catalog", None)
    try:
        specs = tuple(catalog.specs()) if catalog is not None else ()
    except Exception:  # noqa: BLE001
        return None
    destructive = [s.name for s in specs if s.annotations.destructive]
    read_only = [s.name for s in specs if s.annotations.read_only]
    orchestrator = getattr(pillar, "orchestrator", None)
    actions = (
        list(getattr(orchestrator, "actions", ()))
        if orchestrator is not None
        else []
    )
    under = sum(
        1
        for a in actions
        if a.tool_name in destructive and int(a.risk.value) < 3
    )
    return {
        "catalog_size": len(specs),
        "destructive_names": destructive,
        "read_only_names": read_only,
        "annotated_actions": len(actions),
        "under_classified_actions": under,
    }


def _tool_risk_state_for(agent: Any) -> dict[str, Any]:
    """The panel's payload: cached static twin + this tick's live read."""
    static = _tool_risk_state()
    return {
        "available": bool(static.get("available")),
        "static": static,
        "live": {"praxis": _tool_risk_live(agent)},
        "flags": static.get("flags", {}),
        "contract": static.get("contract", {}),
        "contract_held": static.get("contract_held", 0),
        "contract_total": static.get("contract_total", 0),
        "open_items": static.get("open_items", []),
    }


# ── Certification · age is not the predicate (direction 14 / DEP-069..071) ──
#
# The claim the calibration pipeline writes is a point estimate
# (`{certified, success_rate, iterations}`) with no episodes/successes/
# threshold — those live in `sim_metrics.validation`, read only by the unwired
# unified cache.  The read path has no `now`/`max_age`, the payload has no
# `age_s`, meta.json's `created_at` is dropped, and no field can hold a pin.
# `dashboard/stale_cert.py` is the static twin of `examples/stale_cert_probe.py`
# cells A–D, re-derived: one real `CalibrationPipeline.run` is read back from a
# temp cache, the mixture e-process is re-measured against a repeated fixed
# z-test, and the owner read is one AST/signature pass.  The three open items
# (DEP-069 monitor + join, DEP-070 pin channel, DEP-071 claim evidence) are
# reported as flags, not failures; the panel is the observation a fix is read
# against.  The live read is the reasoning calibrator's own outcome stream,
# turned into the same e-value at the contract threshold (0.99).

_STALE_CERT_CACHE: dict[str, dict[str, Any]] = {}


def _stale_cert_state(refresh: bool = False) -> dict[str, Any]:
    """Cached static + measured twin of the stale-certification seam."""
    key = str(_PROJECT_ROOT)
    if not refresh and key in _STALE_CERT_CACHE:
        return _STALE_CERT_CACHE[key]
    try:
        from dashboard.stale_cert import analyze as analyze_stale_cert
    except ImportError:  # imported as a top-level module (server.py on sys.path)
        from stale_cert import analyze as analyze_stale_cert  # type: ignore[no-redef]
    res = analyze_stale_cert(_PROJECT_ROOT)
    _STALE_CERT_CACHE[key] = res
    return res


def _stale_cert_live(agent: Any) -> dict[str, Any] | None:
    """The live reasoning calibrator's outcome stream, read as a claim's evidence."""
    reasoning = getattr(getattr(agent, "cognition", None), "reasoning", None)
    cal = getattr(reasoning, "calibrator", None)
    if cal is None:
        return None
    try:
        from dashboard.stale_cert import (
            P0_CLAIM,
            WINDOW,
            _contract_threshold,
            _stream_evidence,
        )
    except ImportError:
        from stale_cert import (  # type: ignore[no-redef]
            P0_CLAIM,
            WINDOW,
            _contract_threshold,
            _stream_evidence,
        )
    preds = list(getattr(cal, "_predictions", ()) or ())[-WINDOW:]
    if not preds:
        return {
            "window_n": 0,
            "window_successes": 0,
            "log10_e_contract": None,
            "alarm_contract": False,
            "log10_e_claim": None,
            "alarm_claim": False,
            "claim_attached": bool(getattr(agent, "calibration_cache", None)),
            "age_s": None,
        }
    n = len(preds)
    successes = sum(1 for _, ok in preds if ok)
    contract = _stream_evidence(_contract_threshold(), successes, n)
    claim = _stream_evidence(P0_CLAIM, successes, n)
    return {
        "window_n": n,
        "window_successes": successes,
        "log10_e_contract": contract["log10_e"],
        "alarm_contract": contract["alarmed"],
        "log10_e_claim": claim["log10_e"],
        "alarm_claim": claim["alarmed"],
        # nothing in the loop holds a claim to age: the cache has 0 loop importers
        "claim_attached": bool(getattr(agent, "calibration_cache", None)),
        "age_s": None,
    }


def _stale_cert_state_for(agent: Any) -> dict[str, Any]:
    """The panel's payload: cached static twin + this tick's live e-value."""
    static = _stale_cert_state()
    return {
        "available": bool(static.get("available")),
        "static": static.get("static", {}),
        "measured": static.get("measured", {}),
        "live": {"reasoning": _stale_cert_live(agent)},
        "flags": static.get("flags", {}),
        "contract": static.get("contract", {}),
        "contract_held": static.get("contract_held", 0),
        "contract_total": static.get("contract_total", 0),
        "open_items": static.get("open_items", []),
        "error": static.get("error"),
    }


# ── Reflex path · deadline (direction 15 / DEP-072, DEP-073) ──────────────
#
# The architecture claims a reflex layer at 1 kHz on a dedicated thread.  The
# probe measured what deadline the loop actually has: `Agent.run` is
# `await tick(); await sleep(tick_period)`, so the period is work + sleep.  A
# 25 ms JEPA turned the 100 Hz loop into ~25 Hz and nothing counted the slip
# (DEP-072) — fixed by a read-only `ReflexDeadlineMonitor` that records each
# tick's work against `ReflexConfig.max_latency_ms` (10 ms).  The interpolated
# stream was computed and thrown away (DEP-073: 400 interpolated, 1 executed,
# last waypoint never emitted) — fixed by `ChunkCursor`, one command per
# control tick.  `dashboard/reflex_deadline.py` re-derives the probe's cells:
# a real slow tick through `Agent.tick`, a 5-waypoint chunk over 500 ticks,
# one `SafetyEnforcer` step across the box, one watchdog interval and the class
# identity of the two `EmergencyStop`s.  DEP-074 (rate bound / dof refusal) is
# fixed in iteration-076 and its two statements joined the contract.  The two
# still-open follow-ups (DEP-075 watchdog, DEP-076 e-stop) are reported as
# flags with their cell D/E readings as rows, not as failures; the panel is
# the observation a regression is read against.

_REFLEX_DEADLINE_CACHE: dict[str, dict[str, Any]] = {}


def _reflex_deadline_state(refresh: bool = False) -> dict[str, Any]:
    """Cached static + measured twin of the reflex deadline."""
    key = str(_PROJECT_ROOT)
    if not refresh and key in _REFLEX_DEADLINE_CACHE:
        return _REFLEX_DEADLINE_CACHE[key]
    try:
        from dashboard.reflex_deadline import analyze as analyze_reflex_deadline
    except ImportError:  # imported as a top-level module (server.py on sys.path)
        from reflex_deadline import analyze as analyze_reflex_deadline  # type: ignore[no-redef]
    res = analyze_reflex_deadline(_PROJECT_ROOT)
    _REFLEX_DEADLINE_CACHE[key] = res
    return res


def _reflex_deadline_live(agent: Any) -> dict[str, Any] | None:
    """The live agent's own deadline counters, when it has a reflex loop."""
    monitor = getattr(agent, "deadline", None)
    if monitor is None:
        return None
    last = getattr(monitor, "last_report", None)
    return {
        "tick": int(getattr(monitor, "tick", 0) or 0),
        "overrun_count": int(getattr(monitor, "overrun_count", 0) or 0),
        "max_work_s": getattr(monitor, "max_work_s", None),
        "budget_s": getattr(monitor, "budget_s", None),
        "last_report": last.to_dict() if hasattr(last, "to_dict") else None,
    }


def _reflex_deadline_state_for(agent: Any) -> dict[str, Any]:
    """The panel's payload: cached static twin + this tick's live counters."""
    static = _reflex_deadline_state()
    return {
        "available": bool(static.get("available")),
        "static": static.get("static", {}),
        "measured": static.get("measured", {}),
        "live": {"reflex": _reflex_deadline_live(agent)},
        "flags": static.get("flags", {}),
        "contract": static.get("contract", {}),
        "contract_held": static.get("contract_held", 0),
        "contract_total": static.get("contract_total", 0),
        "open_items": static.get("open_items", []),
        "error": static.get("error"),
    }


# ── Policy context · who owns the frames the policy saw (direction 16 / DEP-077..079) ──
#
# Diagram 6 (runtime block) claims N inference contexts (one per agent),
# observation ring buffers (size 10) and a shared world state (lock-free dict @
# 200 Hz).  `examples/vla_context_probe.py` measured what exists instead: the
# only retention is `CortexLayer.buffer` (a depth-10 `DiscrepancyBuffer` that
# stores the producer's frame by reference, so a reused driver frame leaves ten
# aliases of the newest frame; DEP-077), one `_policy` slot per agent with no
# context object and a synchronous 25 ms policy call on the event loop
# (DEP-078), and no world/ring object at all with the loop's publish ceiling at
# its tick period, 100 Hz (DEP-079).  `dashboard/policy_context.py` re-derives
# the probe's cells A–C.  The three are open items and are reported as flags,
# not failures; the contract statements describe the measurement, so a fix
# flips a flag and fails the statement that names the defect.

_POLICY_CONTEXT_CACHE: dict[str, dict[str, Any]] = {}


def _policy_context_state(refresh: bool = False) -> dict[str, Any]:
    """Cached static + measured twin of the policy context (direction 16)."""
    key = str(_PROJECT_ROOT)
    if not refresh and key in _POLICY_CONTEXT_CACHE:
        return _POLICY_CONTEXT_CACHE[key]
    try:
        from dashboard.policy_context import analyze as analyze_policy_context
    except ImportError:  # imported as a top-level module (server.py on sys.path)
        from policy_context import analyze as analyze_policy_context  # type: ignore[no-redef]
    res = analyze_policy_context(_PROJECT_ROOT)
    _POLICY_CONTEXT_CACHE[key] = res
    return res


def _policy_context_live(agent: Any) -> dict[str, Any] | None:
    """The live agent's own policy slot and observation buffer, when it has a JEPA layer."""
    jepa = getattr(agent, "jepa", None)
    if jepa is None:
        return None
    cortex = getattr(agent, "cortex", None)
    buf = getattr(cortex, "buffer", None)
    entries = list(getattr(buf, "buffer", []) or [])
    return {
        "policy_slots": 1 if hasattr(jepa, "_policy") else 0,
        "policy_loaded": getattr(jepa, "_policy", None) is not None,
        "context_attrs": sorted(
            n
            for n in dir(jepa)
            if any(tok in n for tok in ("context", "pool", "queue", "lock"))
        ),
        "buffer_entries": len(entries),
        "buffer_max_size": getattr(buf, "_max_size", None),
    }


def _policy_context_state_for(agent: Any) -> dict[str, Any]:
    """The panel's payload: cached static twin + this tick's live policy slot."""
    static = _policy_context_state()
    return {
        "available": bool(static.get("available")),
        "static": static.get("static", {}),
        "measured": static.get("measured", {}),
        "live": {"policy": _policy_context_live(agent)},
        "flags": static.get("flags", {}),
        "contract": static.get("contract", {}),
        "contract_held": static.get("contract_held", 0),
        "contract_total": static.get("contract_total", 0),
        "open_items": static.get("open_items", []),
        "error": static.get("error"),
    }


# ── Command plane · who carries a command (direction 17 / DEP-081..085) ──
#
# Diagram 8 draws a ROS 2 topic graph (partial_action per agent,
# coordinator/full_action, reflex/safe_action, fsm/phase).  architecture-gaps
# §7: no ROS2 integration anywhere.  `examples/transport_probe.py` measured what
# carries a command instead: nothing crosses but an object reference
# (`Coordinator._extract_command` reads `soma._last_command`), the message has no
# stamp and cannot be rebuilt from its own dump (DEP-083), with a body bridge
# attached three writes land per coordinator tick and the last one is zero
# (DEP-082), `Coordinator.boot()` leaves sub-agents IDLE and `_safe_agent_tick`
# never ticks IDLE while re-arming a latched SAFE_STOP (DEP-081), the only
# transport object has 0 production importers and drops 50/150 silently
# (DEP-084), and the 200 Hz coordinator drives 100 Hz sub-agents at ~143 Hz
# (DEP-085).  `dashboard/command_plane.py` re-derives cells A–D.  All five are
# open items and reported as flags, not failures; the contract statements
# describe the measurement, so a fix flips a flag and fails the statement that
# names the defect.

_COMMAND_PLANE_CACHE: dict[str, dict[str, Any]] = {}


def _command_plane_state(refresh: bool = False) -> dict[str, Any]:
    """Cached static + measured twin of the command plane (direction 17)."""
    key = str(_PROJECT_ROOT)
    if not refresh and key in _COMMAND_PLANE_CACHE:
        return _COMMAND_PLANE_CACHE[key]
    try:
        from dashboard.command_plane import analyze as analyze_command_plane
    except ImportError:  # imported as a top-level module (server.py on sys.path)
        from command_plane import analyze as analyze_command_plane  # type: ignore[no-redef]
    res = analyze_command_plane(_PROJECT_ROOT)
    _COMMAND_PLANE_CACHE[key] = res
    return res


def _command_plane_live(agent: Any) -> dict[str, Any] | None:
    """The live agent's own soma command slot and mode, when it has a soma layer."""
    soma = getattr(agent, "soma", None)
    if soma is None:
        return None
    last = getattr(soma, "_last_command", None)
    bridge = getattr(agent, "_body_bridge", None)
    mode = getattr(agent, "mode", None)
    return {
        "soma_last_command": None if last is None else round(float(last.abs().max()), 4),
        "bridge_connected": bool(getattr(bridge, "connected", False)) if bridge is not None else False,
        "mode": getattr(mode, "value", None),
    }


def _command_plane_state_for(agent: Any) -> dict[str, Any]:
    """The panel's payload: cached static twin + this tick's live soma slot."""
    static = _command_plane_state()
    return {
        "available": bool(static.get("available")),
        "static": static.get("static", {}),
        "measured": static.get("measured", {}),
        "live": {"command": _command_plane_live(agent)},
        "flags": static.get("flags", {}),
        "contract": static.get("contract", {}),
        "contract_held": static.get("contract_held", 0),
        "contract_total": static.get("contract_total", 0),
        "open_items": static.get("open_items", []),
        "error": static.get("error"),
    }


# ── Arbitration · shared-axis collision (direction 11, DEP-048..051) ──
#
# Direction 11 (cross-pillar arbitration on a shared axis) measured what
# apply_feedback_batch() does when two pillars push one axis in the same batch:
#
#   DEP-048  the composition rule is **last-writer-wins by batch position** and
#            the earlier offers are silently overwritten.  Priority is not
#            confidence (a 0.05 arriving last beats a 0.95) and not the axis
#            owner; batch order is the literal [cognition, praxis, mneme] of
#            agent._pillar_map, so Mneme outranks Cognition on
#            consolidate_prune.  apply_feedback() on the same two feedbacks
#            gives the sum: a batch and a loop are two different operators.
#   DEP-049  the event log records the drop as a move: phase 5 emits a
#            FEEDBACK_APPLIED per *offered* feedback (2 events for 1 step) with
#            position_before reconstructed as pos_after - eff*(1-d), which is
#            wrong under a clip, and TensionEventType has no SUPERSEDED member.
#   DEP-050  a dropped offer still spends cooldown (check_and_apply runs in
#            phase 1 for every offer: 3 offers -> 1 step, 3 cooldown hits) and
#            the agent counts offers (2) where the engine counts steps (1).
#   DEP-051  detect_cross_pillar_conflicts() reads the phantom events, measures
#            magnitude (min(sum|totals|/2)) not disagreement and pools the
#            whole log, so it reports a conflict that never disagreed-in-effect
#            and keeps reporting it after the axis is idle.
#
# What this panel adds: an *observer* of the batch entry point.  The framework
# has no expression for "offered but not applied" (DEP-049), so the only way
# to show the drop is to count it from outside: ArbitrationProbe wraps
# engine.apply_feedback_batch, groups the offers by axis in batch order, and
# reports offered / stepped / dropped, the FEEDBACK_APPLIED events emitted for
# dropped offers, and the cooldown hit_count move on the dropped offers'
# (pillar, axis) key.  Every count is a **dashboard-side observation, not
# framework telemetry**.  The measured counterpart is
# examples/arbitration_probe.py cells A-F; tests/dashboard/test_arbitration_viz.py
# checks the two against each other.

ARBITRATION_AXIS = "consolidate_prune"
ARBITRATION_RULE = "last_writer_wins"

_ARBITRATION_SITES: dict[str, Any] | None = None


def _arbitration_sites() -> dict[str, Any]:
    """Static: every literal ``Feedback(tension_axis_id=...)`` site in the package.

    Mirrors examples/arbitration_probe.py::_feedback_sites (AST only, no
    import of the scanned modules): the emitting package is the directory
    under isonome/, the axis owner is ``EquilibriumEngine.DEFAULT_AXES``.
    """
    global _ARBITRATION_SITES
    if _ARBITRATION_SITES is not None:
        return _ARBITRATION_SITES
    import ast as _ast

    owners: dict[str, str] = {}
    try:
        from isonome.equilibrium import EquilibriumEngine as _Engine
        owners = {a.id: a.pillar.value for a in _Engine.DEFAULT_AXES}
    except Exception:
        owners = {}
    sites: list[dict[str, Any]] = []
    root = _PROJECT_ROOT / "isonome"
    try:
        paths = sorted(root.rglob("*.py")) if root.is_dir() else []
    except Exception:
        paths = []
    for path in paths:
        try:
            src = path.read_text()
        except OSError:
            continue
        if "tension_axis_id=" not in src:
            continue
        try:
            tree = _ast.parse(src)
        except SyntaxError:
            continue
        for node in _ast.walk(tree):
            if isinstance(node, _ast.Call) and getattr(node.func, "id", None) == "Feedback":
                for kw in node.keywords:
                    if kw.arg == "tension_axis_id" and isinstance(kw.value, _ast.Constant):
                        axis = kw.value.value
                        pkg = path.parent.name
                        try:
                            rel = str(path.relative_to(_PROJECT_ROOT))
                        except ValueError:
                            rel = str(path)
                        sites.append({
                            "file": rel,
                            "line": kw.value.lineno,
                            "axis": axis,
                            "axis_owner": owners.get(axis),
                            "emitting_package": pkg,
                            "cross_pillar": axis in owners and pkg != owners[axis],
                        })
    writers: dict[str, list[str]] = {}
    for s in sites:
        tag = f"{s['emitting_package']}@{s['file'].split('/')[-1]}:{s['line']}"
        writers.setdefault(s["axis"], []).append(tag)
    multi_site = {a: w for a, w in writers.items() if len(w) > 1}
    multi_writer = {
        a: sorted({t.split("@")[0] for t in w})
        for a, w in multi_site.items()
        if len({t.split("@")[0] for t in w}) > 1
    }
    cross = [s for s in sites if s["cross_pillar"]]
    _ARBITRATION_SITES = {
        "sites": sites,
        "site_count": len(sites),
        "writers": writers,
        "axes_multi_site": multi_site,
        "axes_multi_writer": multi_writer,
        "cross_pillar_sites": cross,
        "cross_pillar_count": len(cross),
    }
    return _ARBITRATION_SITES


def _log_feedback_counts(log: Any) -> tuple[int, int] | None:
    """(FEEDBACK_APPLIED, CLIPPED) event counts, or None if not observable."""
    if log is None:
        return None
    try:
        counts = log.count_by_type()
        return (
            int(counts.get(TensionEventType.FEEDBACK_APPLIED, 0)),
            int(counts.get(TensionEventType.CLIPPED, 0)),
        )
    except Exception:
        return None


def _cooldown_hit_counts(cd: Any) -> dict[tuple[str, str], int]:
    """Snapshot of (pillar, axis) -> hit_count; empty when cooldown is off."""
    if cd is None:
        return {}
    try:
        return {
            k: int(v.get("hit_count", 0))
            for k, v in getattr(cd, "_state", {}).items()
        }
    except Exception:
        return {}


class ArbitrationProbe:
    """Dashboard-side observer of how the engine composes one feedback batch.

    Wraps ``EquilibriumEngine.apply_feedback_batch`` — the only composition
    point in the API (``apply_feedback`` is single-offer and adds).  For each
    batch it records what was offered, how many distinct axes actually stepped
    (phase 2 iterates ``updates`` keys, one per axis), which offers were
    overwritten, the FEEDBACK_APPLIED events emitted for those overwritten
    offers, and whether their (pillar, axis) cooldown hit_count moved during
    the batch.  The framework has no "superseded" event (DEP-049), so these
    counts exist nowhere else; they are a dashboard-side observation, not
    framework telemetry.
    """

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.batches = 0
        self.offered = 0
        self.steps = 0
        self.dropped = 0
        self.collision_batches = 0
        self.collision_axes: dict[str, int] = {}
        self.dropped_by_axis: dict[str, int] = {}
        self.winner_by_axis: dict[str, str] = {}
        self.phantom_events = 0
        self.cooldown_hits_dropped = 0
        self.confidence_inversions = 0
        self.last_batch: dict[str, Any] | None = None
        self._install(engine)

    def _install(self, engine: Any) -> None:
        original = engine.apply_feedback_batch
        probe = self

        def observed(feedbacks: Any) -> Any:
            fbs = list(feedbacks)
            involved = {fb.tension_axis_id for fb in fbs}
            pos_before = {
                a: float(ax.position) for a, ax in engine._axes.items() if a in involved
            }
            log = getattr(engine, "_event_log", None)
            events_before = _log_feedback_counts(log)
            cd = getattr(engine, "_feedback_cooldown", None)
            cd_before = _cooldown_hit_counts(cd)
            out = original(feedbacks)
            events_after = _log_feedback_counts(log)
            cd_after = _cooldown_hit_counts(cd)
            pos_after = {
                a: float(ax.position) for a, ax in engine._axes.items() if a in involved
            }
            try:
                probe._record(fbs, events_before, events_after, cd_before, cd_after,
                              pos_before, pos_after)
            except Exception:
                pass
            return out

        engine.apply_feedback_batch = observed

    def _record(
        self,
        fbs: list[Any],
        events_before: tuple[int, int] | None,
        events_after: tuple[int, int] | None,
        cd_before: dict[tuple[str, str], int],
        cd_after: dict[tuple[str, str], int],
        pos_before: dict[str, float],
        pos_after: dict[str, float],
    ) -> None:
        axes = getattr(self.engine, "_axes", {})
        groups: dict[str, list[Any]] = {}
        for fb in fbs:
            groups.setdefault(fb.tension_axis_id, []).append(fb)
        known = [a for a in groups if a in axes]
        steps = len(known)
        dropped = sum(len(groups[a]) - 1 for a in known)
        collided = [a for a in known if len(groups[a]) > 1]

        self.batches += 1
        self.offered += len(fbs)
        self.steps += steps
        self.dropped += dropped
        if collided:
            self.collision_batches += 1
        for a in collided:
            self.collision_axes[a] = self.collision_axes.get(a, 0) + 1
            winners = groups[a]
            self.winner_by_axis[a] = winners[-1].source.value
            self.dropped_by_axis[a] = self.dropped_by_axis.get(a, 0) + len(winners) - 1
            if any(fb.confidence > winners[-1].confidence + 1e-12 for fb in winners[:-1]):
                self.confidence_inversions += 1
            for fb in winners[:-1]:
                key = (fb.source.value, a)
                if cd_after.get(key, 0) > cd_before.get(key, 0):
                    self.cooldown_hits_dropped += 1

        if events_before is not None and events_after is not None:
            self.phantom_events += max(0, (events_after[0] - events_before[0]) - steps)

        entries = []
        for a in known:
            g = groups[a]
            for i, fb in enumerate(g):
                entries.append({
                    "pillar": fb.source.value,
                    "axis": a,
                    "signal": round(float(fb.signal), 4),
                    "confidence": round(float(fb.confidence), 4),
                    "applied": i == len(g) - 1,
                })
        self.last_batch = {
            "offered": len(fbs),
            "steps": steps,
            "dropped": dropped,
            "collision_axes": collided,
            "entries": entries,
            "actual_change": {
                a: round(pos_after.get(a, 0.0) - pos_before.get(a, 0.0), 4) for a in known
            },
        }


def _arbitration_state(agent: IsonomeAgent) -> dict[str, Any] | None:
    """Read-only shared-axis arbitration view for one agent (DEP-048..051)."""
    engine = getattr(agent, "engine", None)
    if engine is None:
        return None
    facts = _arbitration_sites()
    probe = getattr(agent, "_dashboard_arbitration_probe", None)
    log = getattr(engine, "_event_log", None)
    event_types = sorted(t.value for t in TensionEventType)
    has_superseded = any(
        ("supersed" in t or "drop" in t or "overrid" in t) for t in event_types
    )

    try:
        batch_order = [p.value for p in agent._pillar_map.keys()]
    except Exception:
        batch_order = []

    crossings: list[dict[str, Any]] = []
    if log is not None:
        try:
            for c in log.detect_cross_pillar_conflicts():
                pillars = c.get("pillars", [])
                crossings.append({
                    "axis": c.get("axis_id", ""),
                    "pillars": [
                        p.value if hasattr(p, "value") else str(p) for p in pillars
                    ],
                    "conflict_intensity": round(float(c.get("conflict_intensity", 0.0)), 4),
                    "opposing_deltas": {
                        (p.value if hasattr(p, "value") else str(p)): round(float(v), 4)
                        for p, v in (c.get("opposing_deltas") or {}).items()
                    },
                })
        except Exception:
            crossings = []

    observed = {
        "batches": probe.batches if probe is not None else 0,
        "offered": probe.offered if probe is not None else 0,
        "steps": probe.steps if probe is not None else 0,
        "dropped": probe.dropped if probe is not None else 0,
        "collision_batches": probe.collision_batches if probe is not None else 0,
        "collision_axes": dict(probe.collision_axes) if probe is not None else {},
        "dropped_by_axis": dict(probe.dropped_by_axis) if probe is not None else {},
        "winner_by_axis": dict(probe.winner_by_axis) if probe is not None else {},
        "phantom_events": probe.phantom_events if probe is not None else 0,
        "cooldown_hits_dropped": probe.cooldown_hits_dropped if probe is not None else 0,
        "confidence_inversions": probe.confidence_inversions if probe is not None else 0,
        "last_batch": probe.last_batch if probe is not None else None,
    }

    dropped_axes = set(observed["dropped_by_axis"])
    detector_on_drop = any(c["axis"] in dropped_axes for c in crossings)

    rows: list[dict[str, Any]] = []
    for axis_id, axis in engine._axes.items():
        rows.append({
            "axis": axis_id,
            "owner": axis.pillar.value,
            "writers": facts["writers"].get(axis_id, []),
            "collisions": (probe.collision_axes.get(axis_id, 0) if probe is not None else 0),
            "dropped": (probe.dropped_by_axis.get(axis_id, 0) if probe is not None else 0),
            "last_winner": (probe.winner_by_axis.get(axis_id) if probe is not None else None),
            "position": round(float(axis.position), 4),
        })

    return {
        "available": True,
        "source": "dashboard ArbitrationProbe over engine.apply_feedback_batch "
                  "(direction 11) + AST site scan",
        "observed": probe is not None,
        "rule": ARBITRATION_RULE,
        "rule_evidence": "examples/arbitration_probe.py cells A/B — engine equals "
                         "last_writer on 3 scripted pairs and the 3-feedback menu",
        "batch_order": batch_order,
        "event_types": event_types,
        "has_superseded_event_type": has_superseded,
        "sites": facts["sites"],
        "site_count": facts["site_count"],
        "writers": facts["writers"],
        "axes_multi_site": facts["axes_multi_site"],
        "axes_multi_writer": facts["axes_multi_writer"],
        "cross_pillar_sites": facts["cross_pillar_sites"],
        "cross_pillar_count": facts["cross_pillar_count"],
        "observed_counts": observed,
        "conflict_reports": crossings,
        "cooldown_manager": getattr(engine, "_feedback_cooldown", None) is not None,
        "rows": rows,
        "flags": {
            "dep048": observed["dropped"] > 0,
            "dep049": observed["phantom_events"] > 0,
            "dep050": observed["cooldown_hits_dropped"] > 0,
            "dep051": detector_on_drop,
        },
        "counters": {
            "engine_total_feedback_received": int(getattr(engine, "total_feedback_received", 0)),
            "engine_feedback_count": int(getattr(engine, "_feedback_count", 0)),
            "agent_feedback_applied": int(getattr(agent, "_feedback_applied", 0)),
        },
    }


def extract_agent_state(agent: IsonomeAgent) -> dict[str, Any]:
    """Extract all dashboard-relevant state from a live agent."""
    engine = agent.engine
    axes = []
    vt = engine._velocity_tracker
    for axis_id, axis in engine._axes.items():
        axis_data = {
            "id": axis.id,
            "pillar": axis.pillar.value,
            "pole_left": axis.pole_left,
            "pole_right": axis.pole_right,
            "position": axis.position,
            "default_position": axis.default_position,
            "damping": axis.damping,
            "learning_rate": axis.learning_rate,
            "drift": abs(axis.position - axis.default_position),
        }
        # Add velocity/momentum data if tracker is available
        if vt is not None:
            axis_data["velocity"] = vt.get_velocity(axis_id)
            axis_data["momentum_score"] = vt.get_momentum_score(axis_id)
            axis_data["reversal_count"] = vt.get_reversal_count(axis_id)
            axis_data["reversal_rate"] = round(vt.get_reversal_rate(axis_id), 3)
            # Position history for sparkline (most recent 30 points)
            hist = vt._position_history.get(axis_id)
            if hist is not None:
                axis_data["position_history"] = list(hist)[-30:]
            else:
                axis_data["position_history"] = []
        else:
            # Fallback: get history from engine if no velocity tracker
            hist = engine._history.get(axis_id)
            if hist is not None and len(hist) > 0:
                axis_data["position_history"] = list(hist)[-30:]
            else:
                axis_data["position_history"] = []
            axis_data["velocity"] = 0.0
            axis_data["momentum_score"] = 0.0
            axis_data["reversal_count"] = 0
            axis_data["reversal_rate"] = 0.0
        axes.append(axis_data)

    # Compute stress level
    if axes:
        squared = sum(a["drift"] ** 2 for a in axes)
        stress = math.sqrt(squared / len(axes))
    else:
        stress = 0.0

    # Oscillation info
    oscillating = []
    for axis_id, hist in engine._history.items():
        if len(hist) >= 4:
            n = len(hist)
            mean = sum(hist) / n
            variance = sum((x - mean) ** 2 for x in hist) / n
            stddev = math.sqrt(variance)
            if stddev > engine._oscillation_threshold:
                oscillating.append(axis_id)

    # Behavior profile
    bp = engine.get_behavior_profile()

    # Adaptive damping
    ad = engine.adaptive_damping
    ad_state = None
    if ad is not None:
        # Per-axis detail: effective damping vs base, severity, stability counter
        axis_detail = {}
        all_eff = ad.all_effective_dampings()
        for axis_id, eff_damp in all_eff.items():
            axis_obj = engine._axes.get(axis_id)
            base = axis_obj.damping if axis_obj else eff_damp
            axis_detail[axis_id] = {
            "effective_damping": round(eff_damp, 4),
            "base_damping": round(base, 4),
            "damping_delta": round(eff_damp - base, 4),
            "oscillation_severity": round(ad.get_oscillation_severity(axis_id), 4),
            "stability_counter": ad.get_stability_counter(axis_id),
            "pillar": engine._axes[axis_id].pillar.value if axis_id in engine._axes else "unknown",
            }
        ad_state = {
        "enabled": True,
        "total_adaptations": ad.total_adaptations,
        "preemptive_oscillation_count": ad.preemptive_oscillation_count,
        "damping_min": ad.damping_min,
        "damping_max": ad.damping_max,
        "boost_rate": ad.boost_rate,
        "decay_rate": ad.decay_rate,
        "stability_window": ad.stability_window,
        "preemptive_boost_rate": ad.preemptive_boost_rate,
        "axis_detail": axis_detail,
        }

    # Pillar activity
    pillar_activity = {}
    for p_type, pillar in agent._pillar_map.items():
        view = engine.view_for(p_type)
        # Convert view data to dashboard-friendly format
        # own_axes / cross_axes: view returns dicts {id: position}, dashboard needs ID lists
        own_axis_ids = list(view.own_axes.keys())
        cross_axis_ids = list(view.cross_axes.keys())
        # drift: view returns {id: float}, provide RMS aggregate + per-axis detail
        drifts = list(view.drift.values())
        rms_drift = (sum(d * d for d in drifts) / len(drifts)) ** 0.5 if drifts else 0.0

        pillar_activity[p_type.value] = {
            "own_axes": own_axis_ids,
            "cross_axes": cross_axis_ids,
            "stress_level": view.stress_level,
            "oscillating": list(view.oscillating),
            "drift": rms_drift,
            "per_axis_drift": view.drift,
            "initialized": pillar.initialized,
        }

    # Attention budget (if cognition pillar has attention)
    attention = None
    if (
        agent.cognition is not None
        and hasattr(agent.cognition, 'attention')
        and agent.cognition.attention is not None
    ):
        att = agent.cognition.attention
        att_stats = att.stats if isinstance(att.stats, dict) else att.stats.__dict__
        budget = att.budget

        # Top chunks with scores and metadata
        top_chunks_list = []
        try:
            for chunk in att.get_top_chunks(10):
                chunk_score = chunk.attention_score()
                top_chunks_list.append({
                    "content": chunk.content[:120],  # truncate for dashboard
                    "token_count": chunk.token_count,
                    "attention_score": round(chunk_score, 4),
                    "mutual_info": round(chunk.mutual_info, 4),
                    "task_relevance": round(chunk.task_relevance, 4),
                    "surprisal": round(chunk.surprisal, 4),
                    "recency": round(chunk.recency, 4),
                    "importance_tags": list(chunk.importance_tags),
                })
        except Exception:
            pass  # Graceful fallback if scoring fails

        attention = {
            "token_capacity": budget.token_capacity,
            "tokens_used": budget.tokens_used,
            "utilization": att_stats.get("utilization", 0.0),
            "chunks_active": att_stats.get("chunks_active", 0),
            "gc_cycles": att_stats.get("gc_cycles", 0),
            "entropy_estimate": att_stats.get("entropy_estimate", 0.0),
            "total_kept": att_stats.get("total_kept", 0),
            "total_compressed": att_stats.get("total_compressed", 0),
            "total_pruned": att_stats.get("total_pruned", 0),
            "enforcement": att_stats.get("enforcement", {
                "policy": "reject",
                "threshold": 0.9,
                "auto_gc_triggered": 0,
                "rejections": 0,
                "auto_compressions": 0,
                "oversized_rejections": 0,
                "post_gc_rejections": 0,
            }),
            "rejected_queue": att_stats.get("rejected_queue", {
                "current_size": 0,
                "max_size": 64,
                "total_enqueued": 0,
                "total_dequeued": 0,
                "total_evicted": 0,
                "total_dropped": 0,
            }),
            "splitting": att_stats.get("splitting", {
                "total_splits": 0,
                "total_fragments_produced": 0,
                "total_fragments_dropped": 0,
            }),
            "top_chunks": top_chunks_list,
        }

    # Mneme stats
    mneme_stats = None
    if agent.mneme is not None and hasattr(agent.mneme, 'mneme') and agent.mneme.mneme is not None:
        mm = agent.mneme.mneme
        ms = mm._stats
        mneme_stats = {
            "working_count": len(mm._working) if hasattr(mm, '_working') else ms.working_count,
            "episodic_count": len(mm._episodic) if hasattr(mm, '_episodic') else ms.episodic_count,
            "semantic_count": len(mm._semantic) if hasattr(mm, '_semantic') else ms.semantic_count,
            "total_consolidations": ms.total_consolidations,
            "total_pruned": ms.total_pruned,
            "total_rehearsals": ms.total_rehearsals,
            "total_retrievals": ms.total_retrievals,
        }
        # Retention / decay view (DEP-015 incremental decay, DEP-016 engine bind).
        # The stalest decay anchor is how long since consolidation last ran; an
        # unbound pillar reports engine_bound=False (no equilibrium view -> no
        # _on_equilibrium_sync -> no per-tick consolidation or modulation).
        pillar_engine = getattr(agent.mneme, "_engine", None)
        mneme_stats["retention"] = _mneme_retention(
            mm, engine_bound=(pillar_engine is not None)
        )
        # Clock contract + anchor integrity (DEP-023 + DEP-024 resolved):
        # whether each mutator honours an injected clock and whether this
        # store's anchors are even on the wall epoch the forecast assumes.
        mneme_stats["retention"]["clock"] = _mneme_clock_state(mm)

    # Calibration
    calibration = None
    if agent.cognition is not None and hasattr(agent.cognition, 'reasoning') and agent.cognition.reasoning is not None:
        cal = agent.cognition.reasoning.calibrator
        calibration = {
            "ece": cal.compute_ece(),
            "bias": cal.compute_bias(),
            "mce": cal.compute_mce(),
            "total_predictions": cal.total_predictions,
        }

    # Metacognition — five-dimensional probe (iter-034)
    metacognition = None
    if agent.cognition is not None and hasattr(agent.cognition, "metacognitive_profile"):
        try:
            metacognition = agent.cognition.metacognitive_profile()
        except Exception:
            metacognition = None

    # Metacognitive probe persistence (iter-036). The probe can round-trip
    # through to_dict()/from_dict(); this reports whether the snapshot is
    # available, how big it is, whether restore actually succeeds, and whether
    # the pillar's serialize() carries the probe window (so a restart keeps
    # the gate calibrated instead of falling back to UNCALIBRATED).
    meta_persistence = None
    _cognition = getattr(agent, "cognition", None)
    _probe = getattr(_cognition, "metacognition", None) if _cognition is not None else None
    if _probe is not None and hasattr(_probe, "to_dict"):
        try:
            snapshot = _probe.to_dict()
            snapshot_bytes = len(json.dumps(snapshot, default=str).encode("utf-8"))
            round_trip_ok = False
            try:
                from isonome.cognition.metacognition import MetacognitiveProbe

                restored = MetacognitiveProbe.from_dict(snapshot)
                original = _probe.summary()
                rebuilt = restored.summary()
                round_trip_ok = (
                    rebuilt.get("trials") == original.get("trials")
                    and rebuilt.get("boundary_probes") == original.get("boundary_probes")
                    and (rebuilt.get("metacognition_index") is None)
                    == (original.get("metacognition_index") is None)
                )
            except Exception:
                round_trip_ok = False
            carries = False
            if _cognition is not None and hasattr(_cognition, "serialize"):
                try:
                    ser = _cognition.serialize() or {}
                    carries = "metacognition" in ser
                except Exception:
                    carries = False
            meta_persistence = {
                "available": True,
                "snapshot_bytes": snapshot_bytes,
                "window_size": snapshot.get("window_size"),
                "min_samples": snapshot.get("min_samples"),
                "trials_in_snapshot": len(snapshot.get("trials", []) or []),
                "boundary_in_snapshot": len(snapshot.get("boundary", []) or []),
                "round_trip_ok": round_trip_ok,
                "pillar_serialize_includes_probe": carries,
            }
        except Exception:
            meta_persistence = {"available": False}

    # Delegation gate — metacognition-aware decisions (iter-035, severity iter-036)
    delegation = None
    gate = None
    praxis = getattr(agent, "praxis", None)
    if praxis is not None:
        orchestrator = getattr(praxis, "orchestrator", None)
        gate = getattr(orchestrator, "_delegation_gate", None) if orchestrator is not None else None
        if gate is None:
            gate = getattr(praxis, "_delegation_gate", None)
    if gate is not None and hasattr(gate, "stats"):
        try:
            gate_stats = dict(gate.stats)
            recent_records = []
            for rec in list(getattr(gate, "records", ()))[-12:]:
                recent_records.append({
                    "action_id": str(rec.action_id),
                    "description": rec.action_description[:80],
                    "risk": rec.action_risk,
                    "mode": rec.mode.name,
                    "decision": rec.decision.name,
                    "ece": round(rec.ece, 4),
                    "bias": round(rec.bias, 4),
                    "reason": rec.reason,
                    "weak_dimensions": list(rec.weak_dimensions),
                    "weak_dimension_scores": [
                        [dim, round(score, 2)]
                        for dim, score in (getattr(rec, "weak_dimension_scores", ()) or ())
                    ],
                    "timestamp": round(float(getattr(rec, "timestamp", 0.0) or 0.0), 3),
                    "escalated": bool(rec.escalated),
                })
            delegation = {
                "mode": gate_stats.get("mode", "UNKNOWN"),
                "calibration_mode": gate_stats.get("calibration_mode", "UNKNOWN"),
                "attached": bool(gate_stats.get("metacognitive_attached", False)),
                "total_checks": gate_stats.get("total_checks", 0),
                "total_delegated": gate_stats.get("total_delegated", 0),
                "total_executed": gate_stats.get("total_executed", 0),
                "total_skipped": gate_stats.get("total_skipped", 0),
                "delegation_rate": round(gate_stats.get("delegation_rate", 0.0), 4),
                "ece": gate_stats.get("ece", 0.0),
                "ece_threshold": gate_stats.get("ece_threshold", 0.0),
                "weak_dimensions": list(gate_stats.get("weak_metacognitive_dimensions", [])),
                "weak_dimension_scores": [
                    [dim, round(float(score), 2)]
                    for dim, score in (gate_stats.get("weak_metacognitive_scores", []) or [])
                ],
                "severity": gate_stats.get("metacognitive_severity", "none"),
                "critical_fraction": gate_stats.get("metacognitive_critical_fraction", 0.0),
                "metacognitive_risk_threshold_effective": gate_stats.get(
                    "metacognitive_risk_threshold_effective",
                    gate_stats.get("metacognitive_risk_threshold", 0),
                ),
                "escalations": gate_stats.get("metacognitive_escalations", 0),
                "metacognitive_threshold": gate_stats.get("metacognitive_threshold", 0.0),
                "metacognitive_risk_threshold": gate_stats.get("metacognitive_risk_threshold", 0),
                "delegation_accuracy": gate_stats.get("delegation_accuracy", 0.0),
                "threshold_adaptations": gate_stats.get("threshold_adaptations", 0),
                "recent_records": recent_records,
            }
        except Exception:
            delegation = None

    # Authority surface (topic 2.4 / DEP-038..040): reachable delegation set,
    # grant-field coverage, evidence-scope.  Read-only; see _authority_state.
    authority = _authority_state(agent, gate)

    # Credit assignment / report identity (direction 10, DEP-041..043).  Keeps
    # a per-agent ledger of counter deltas; read-only, see _credit_state.
    try:
        credit = _credit_state(agent)
    except Exception:
        credit = None

    # SDK surface (topic 3.1 / DEP-044..047): static install closure per public
    # module, extension points, version literals.  Read-only, cached, static.
    try:
        sdk_surface = _sdk_surface_state()
    except Exception:
        sdk_surface = None

    # CLI surface (topic 4.3 / DEP-052..055): static command tree, help
    # coverage, machine channel, discoverability, extension.  Read-only.
    try:
        cli_surface = _cli_surface_state()
    except Exception:
        cli_surface = None

    # Calibration cache TTL contract (DEP-059 / iteration-063): wall-clock
    # measured_at serialized, monotonic cached_at never, expiry counted as an
    # eviction, injectable clock.  Read-only, cached, static+round-trip.
    try:
        cache_ttl = _cache_ttl_state()
    except Exception:
        cache_ttl = None

    # Calibration retention window (DEP-060 resolved / DEP-061 open): the
    # authority channel reads the last `window_size` outcomes.  Cached
    # static twin + this tick's live reads from the reasoning calibrator
    # (the CALIBRATION gauge) and the gate's calibrator.
    try:
        calibrator_window = _calibrator_window_state_for(agent, gate)
    except Exception:
        calibrator_window = None

    # Tool surface declaration (DEP-062 P0 / iteration-067): seven ToolSpecs,
    # one typed input schema, annotations, digests, tools/list — and the two
    # places the declaration stops (Action unchanged, one executor_fn).
    try:
        tool_surface = _tool_surface_state_for(agent)
    except Exception:
        tool_surface = None

    # Tool risk (DEP-064): the declaration's annotations are declared and
    # unread; the planner's confidence ladder is what sets Action.risk.
    try:
        tool_risk = _tool_risk_state_for(agent)
    except Exception:
        tool_risk = None

    # Certification (direction 14 / DEP-069..071): the claim is a point
    # estimate with no n and no threshold, the read path has no age and no pin,
    # and no module in the loop joins the cache to the calibrator.
    try:
        stale_cert = _stale_cert_state_for(agent)
    except Exception:
        stale_cert = None

    # Reflex path (direction 15 / DEP-072, DEP-073): the loop's deadline report
    # and the chunk cursor re-measured against a slow tick and a 5-waypoint
    # chunk; DEP-074..076 reported as open follow-ups.
    try:
        reflex_deadline = _reflex_deadline_state_for(agent)
    except Exception:
        reflex_deadline = None

    # Policy context (direction 16 / DEP-077..079): the frames the policy saw —
    # the depth-10 discrepancy buffer that aliases one live frame, one policy
    # slot per agent with a blocking call, and no world object at a 100 Hz
    # publish ceiling.
    try:
        policy_context = _policy_context_state_for(agent)
    except Exception:  # noqa: BLE001 - the panel reports, it does not raise
        policy_context = None

    # Command plane (direction 17 / DEP-081..085): who carries a command —
    # no transport object, a private-attribute crossing, an unstamped message
    # with a one-way dump, three writes per tick with the last one zero, and a
    # 200 Hz coordinator driving 100 Hz agents at ~143 Hz.
    try:
        command_plane = _command_plane_state_for(agent)
    except Exception:  # noqa: BLE001 - the panel reports, it does not raise
        command_plane = None

    # Arbitration on a shared axis (direction 11 / DEP-048..051): what one
    # feedback batch did to each axis, counted from outside the engine.  See
    # ArbitrationProbe / _arbitration_state.
    try:
        arbitration = _arbitration_state(agent)
    except Exception:
        arbitration = None

    # Task type homeostasis
    tth = agent.task_type_homeostasis
    profiles = {}
    for ptype, profile in tth._profiles.items():
        profiles[ptype] = {
            "observation_count": profile.observation_count,
            "is_converged": profile.is_converged,
            "convergence_ratio": float(profile.convergence_ratio) if not math.isinf(profile.convergence_ratio) else None,
            "norm": [float(x) for x in profile.norm()],
        }

    # Velocity summary
    velocity_summary = None
    if vt is not None:
        velocity_summary = {
            "total_reversals": vt.total_reversals,
            "total_updates": vt.total_updates,
        }

    # Tension event log
    event_log_data = None
    el = engine._event_log
    if el is not None:
        # Event type breakdown
        counts_by_type = el.count_by_type()
        type_breakdown = {
            et.value: count for et, count in counts_by_type.items()
        }

        # Pillar breakdown
        counts_by_source = el.count_by_source()
        pillar_breakdown = {
            p.value: count for p, count in counts_by_source.items()
        }

        # Axis breakdown (top 10 by activity)
        counts_by_axis = el.count_by_axis()
        axis_items = sorted(counts_by_axis.items(), key=lambda x: x[1], reverse=True)[:10]
        axis_breakdown = {k: v for k, v in axis_items}

        # Recent events (last 25)
        recent = el.events()[-25:]
        recent_list = [e.to_dict() for e in recent]

        # Feedback density
        feedback_density = el.feedback_density(window=10)

        # Most active axis
        most_active = el.most_active_axis()

        # Event Log Analysis (iter-032 methods)
        pillar_stress_scores = {}
        try:
            raw_stress = el.pillar_stress_scores()
            pillar_stress_scores = {p.value: round(s, 4) for p, s in raw_stress.items()}
            # Ensure all 3 pillars are present (default 0.0 for pillars with no feedback)
            for pillar_val in ("cognition", "praxis", "mneme"):
                pillar_stress_scores.setdefault(pillar_val, 0.0)
        except Exception:
            pass

        axis_volatility = {}
        try:
            raw_vol = el.axis_volatility()
            axis_volatility = {k: round(v, 4) for k, v in raw_vol.items()}
        except Exception:
            pass

        feedback_bursts = []
        try:
            feedback_bursts = el.detect_feedback_bursts(window=5, threshold=3)
        except Exception:
            pass

        dominant_feedback_source = {}
        try:
            dom_result = el.dominant_feedback_source()
            for axis_id, info in dom_result.items():
                dominant_feedback_source[axis_id] = {
                    "pillar": info.get("pillar", "").value if hasattr(info.get("pillar", ""), "value") else str(info.get("pillar", "")),
                    "total_weight": round(info.get("total_weight", 0.0), 4),
                    "event_count": info.get("event_count", 0),
                }
        except Exception:
            pass

        convergence_from_events = {}
        try:
            conv_result = el.detect_convergence_from_events()
            convergence_from_events = {
                "direction": conv_result.get("direction", "unknown"),
                "confidence": round(conv_result.get("confidence", 0.0), 3),
                "trend_slope": round(conv_result.get("trend_slope", 0.0), 4),
            }
        except Exception:
            pass

        cross_pillar_conflicts = []
        try:
            raw_conflicts = el.detect_cross_pillar_conflicts()
            for c in raw_conflicts:
                pillars = c.get("pillars", [])
                pillar_vals = []
                for p in pillars:
                    pillar_vals.append(p.value if hasattr(p, "value") else str(p))
                cross_pillar_conflicts.append({
                    "pillars": pillar_vals,
                    "axis": c.get("axis_id", ""),
                    "opposing_deltas": [round(d, 4) for d in c.get("opposing_deltas", [])],
                    "conflict_intensity": round(c.get("conflict_intensity", 0.0), 3),
                })
        except Exception:
            pass

        event_log_data = {
            "total_events": el.total_events,
            "current_size": len(el._events),
            "max_events": el.max_events,
            "type_breakdown": type_breakdown,
            "pillar_breakdown": pillar_breakdown,
            "axis_breakdown": axis_breakdown,
            "recent_events": recent_list,
            "feedback_density": round(feedback_density, 3),
            "most_active_axis": most_active or "",
            "pillar_stress_scores": pillar_stress_scores,
            "axis_volatility": axis_volatility,
            "feedback_bursts": feedback_bursts,
            "dominant_feedback_source": dominant_feedback_source,
            "convergence_from_events": convergence_from_events,
            "cross_pillar_conflicts": cross_pillar_conflicts,
            # DEP-025: what the recorded `tick` actually is (an event ordinal,
            # not the agent tick), what identity the events lack, and the FIFO
            # offset the log does not report.
            "identity": _event_identity_state(agent, el),
        }

    # Health score (composite diagnostic)
    health_state = None
    if engine._health_scorer is not None:
        health_state = engine._health_scorer.summary(engine)

    # Convergence detection
    convergence_state = None
    if engine._convergence_detector is not None:
        detector = engine._convergence_detector
        status = detector.current_status
        per_axis_conv = detector.per_axis_status(engine)
        # Trigger detection to update state
        record = detector.detect(engine)
        trend = detector.convergence_trend()
        convergence_state = {
            "overall_status": status.value if status else "unknown",
            "per_axis": {k: v.value for k, v in per_axis_conv.items()},
            "convergence_rate": round(record.convergence_rate, 4),
            "n_converging": record.n_converging,
            "n_diverging": record.n_diverging,
            "n_stable": record.n_stable,
            "total_detections": detector.total_detections,
            "trend": [round(t, 4) for t in trend[-30:]],
        }

    return {
        "agent": {
            "name": agent.identity.name,
            "id": str(agent.identity.id),
            "lifecycle": agent.lifecycle.value,
            "tick_count": agent._tick_count,
            "task_count": agent.state.task_count,
            "error_count": agent.state.error_count,
            "current_task_type": agent.current_task_type,
        },
        "tensions": {
            "axes": axes,
            "stress": stress,
            "oscillating": oscillating,
            "behavior_profile": bp,
        },
        "adaptive_damping": ad_state,
        "safety_envelope": _safety_envelope_state(agent),
        "pillar_activity": pillar_activity,
        "attention": attention,
        "mneme": mneme_stats,
        "calibration": calibration,
        "metacognition": metacognition,
        "meta_persistence": meta_persistence,
        "delegation": delegation,
        "authority": authority,
        "credit": credit,
        "sdk_surface": sdk_surface,
        "cli_surface": cli_surface,
        "cache_ttl": cache_ttl,
        "calibrator_window": calibrator_window,
        "tool_surface": tool_surface,
        "tool_risk": tool_risk,
        "stale_cert": stale_cert,
        "reflex_deadline": reflex_deadline,
        "policy_context": policy_context,
        "command_plane": command_plane,
        "arbitration": arbitration,
        "task_type_profiles": profiles,
        "velocity": velocity_summary,
        "event_log": event_log_data,
        "health": health_state,
        "convergence": convergence_state,
        "feedback_count": engine.total_feedback_received,
        "oscillation_events": engine.total_oscillation_events,
    }


# ── Demo Agent (simulates ticks for visual demo) ────────────────

class LiveAgent:
    """Wraps a real IsonomeAgent and drives it with feedback for live dashboard data.

    The agent is real — all tension dynamics, stress computation, oscillation
    detection, and pillar state are computed by the actual framework. The only
    synthetic input is the random feedback signal that perturbs the engine.
    """

    def __init__(self, name: str = "dashboard-agent", bias_axes: dict[str, float] | None = None):
        self.agent = IsonomeAgent(
            name=name,
            cognition=CognitionPillar(),
            praxis=PraxisPillar(executor_fn=self._demo_executor),
            mneme=MnemePillar(),
        )
        # Optional persistent perturbation plan: {axis_id: signal} applied every
        # tick so a fleet member can be a genuinely stuck agent (used by the
        # read-only fleet view; coupling_w stays 0.0 — no other agent is fed
        # this signal).
        self.bias_axes = dict(bias_axes or {})
        # Enable velocity tracking for momentum/velocity dashboard panel
        self.agent.engine._velocity_tracker = TensionVelocityTracker()
        for axis in self.agent.engine._axes.values():
            self.agent.engine._velocity_tracker.register_axis(axis.id)
        # Enable adaptive damping for the adaptive damping dashboard panel
        self.agent.engine._adaptive_damping = AdaptiveDampingController()
        for axis in self.agent.engine._axes.values():
            self.agent.engine._adaptive_damping.register_axis(axis.id, axis.damping)
        # Wire velocity tracker to adaptive damping for preemptive detection
        self.agent.engine._adaptive_damping.velocity_tracker = self.agent.engine._velocity_tracker
        # Observe the clamp (direction 6 / DEP-018): snapshots the configured
        # base damping before the first tick and counts bindings at _step_axis.
        setattr(self.agent, "_dashboard_safety_probe", SafetyEnvelopeProbe(self.agent.engine))
        # Observe batch composition (direction 11 / DEP-048..051).  The probe
        # must wrap apply_feedback_batch before the first batch of the run.
        setattr(self.agent, "_dashboard_arbitration_probe", ArbitrationProbe(self.agent.engine))
        # NOTE: no FeedbackCooldownManager here on purpose — attaching one
        # changes the axis dynamics of every other panel (a repeated push is
        # damped and no longer reaches the band edge).  `--attach-cooldown`
        # wires one so the ghost cooldown hit of a dropped offer is visible.
        # Enable tension event logging for the event log dashboard panel
        self.agent.engine._event_log = TensionEventLog()
        # Enable health scoring for the convergence & health dashboard panel
        self.agent.engine._health_scorer = EquilibriumHealthScore()
        # Enable convergence detection for the convergence & health dashboard panel
        self.agent.engine._convergence_detector = ConvergenceDetector()
        self.agent.start()
        self.tick_count = 0
        self._demo_executed = False
        # Seeded so the demo roster's pass/fail pattern (and therefore the
        # credit ledger's numbers) is reproducible run to run.
        self._demo_rng = random.Random(7)
        self._lock = threading.Lock()

        # Seed initial attention and memory state
        self._seed_attention()
        self._seed_mneme()
        # Wire a delegation gate so the delegation panel has a real gate to show.
        # The probe's embedded calibrator is used as the gate's ECE channel so
        # both panels report from the same confidence stream.
        probe = getattr(self.agent.cognition, "metacognition", None)
        probe_calibrator = getattr(probe, "calibrator", None)
        if probe_calibrator is not None and self.agent.praxis is not None:
            self.agent.praxis.set_delegation_gate(calibrator=probe_calibrator)
        self._seed_metacognition()
        # Warm the reasoning calibrator so the credit ledger's calibrator
        # channel is live: the recording block in
        # IsonomeAgent._process_execution_outcomes is gated on
        # ``calibrator.total_predictions > 0`` (DEP-042 cold start).  Three
        # pairs is the same seed the credit-assignment probe uses.
        cal = getattr(getattr(self.agent.cognition, "reasoning", None), "calibrator", None)
        if cal is not None and cal.total_predictions == 0:
            for _ in range(3):
                cal.record(0.8, True)

    def _demo_executor(self, action):
        """Executor for the demo roster: mostly succeeds, sometimes raises.

        A 15% failure rate gives the credit ledger something to show on both
        sides (success_rate < 1, an (0.8, False) record when the calibrator is
        warm).  Actions are registered with max_retries=0 so a raising call
        costs no sleep.
        """
        if self._demo_rng.random() < 0.15:
            raise RuntimeError("demo executor: simulated tool failure")
        return "ok"

    def _register_demo_actions(self):
        """Register the one-shot demo roster (LOW risk, no retries)."""
        roster = (
            ("survey the equilibrium state", "probe"),
            ("apply the calibration patch", "patch"),
            ("verify the tension snapshot", "verify"),
        )
        for i, (desc, tool) in enumerate(roster):
            self.agent.praxis.orchestrator.register_action(
                Action(
                    description=desc,
                    tool_name=tool,
                    params={"demo": i},
                    risk=ActionRisk.TRIVIAL,
                    retry_policy=RetryPolicy(max_retries=0),
                )
            )

    def _seed_metacognition(self):
        """Seed the five-dimensional probe so the metacognition panel is live."""
        probe = getattr(self.agent.cognition, "metacognition", None)
        if probe is None:
            return
        rng = random.Random(1337)
        task_types = ["reasoning", "retrieval", "planning"]
        for i in range(36):
            confidence = rng.uniform(0.35, 0.95)
            correct = rng.random() < (confidence - 0.12)
            probe.record_trial(
                confidence=confidence,
                correct=correct,
                task_type=task_types[i % len(task_types)],
                chain_flag=rng.random() < 0.6,
            )
        for _ in range(12):
            known = rng.random() < 0.5
            probe.record_boundary_probe(
                self_reported_known=known,
                correct=known if rng.random() < 0.8 else not known,
            )
        self.agent._sync_metacognitive_profile()

    def _seed_attention(self):
        if self.agent.cognition and self.agent.cognition.attention:
            topics = [
                ("Analyzing equilibrium drift patterns in multi-axis systems", 0.85, 0.9),
                ("Task decomposition strategy for complex workflows", 0.72, 0.75),
                ("Memory consolidation threshold adaptation", 0.65, 0.6),
                ("Safety constraint verification in autonomous mode", 0.55, 0.8),
                ("Context pruning for efficient token usage", 0.45, 0.5),
                ("Recursive reasoning depth calibration", 0.40, 0.7),
                ("Cross-pillar feedback loop optimization", 0.35, 0.4),
                ("Episodic memory retrieval for similar tasks", 0.28, 0.3),
                ("Parallel execution DAG scheduling", 0.20, 0.65),
                ("Semantic pattern extraction from working memory", 0.15, 0.35),
            ]
            for content, mi, tr in topics:
                self.agent.cognition.attention.add_chunk(
                    content,
                    token_count=random.randint(100, 800),
                    mutual_info=mi,
                    task_relevance=tr,
                )

    def _seed_mneme(self):
        if self.agent.mneme and self.agent.mneme.mneme:
            entries = [
                ("Deployed model v0.3.2 with improved calibration", 0.8, ("deploy", "model")),
                ("Fixed DAG cycle detection in orchestrator", 0.7, ("bug", "orchestrator")),
                ("Research: homeostatic regulation bounds", 0.75, ("research", "equilibrium")),
                ("Refactored attention chunk scoring", 0.6, ("refactor", "attention")),
                ("Added cross-pillar integration tests", 0.65, ("test", "integration")),
                ("Explored multi-agent coordination", 0.5, ("research", "multi-agent")),
                ("Calibration ECE at 0.08 after 50 predictions", 0.55, ("calibration", "metrics")),
            ]
            for content, sig, tags in entries:
                self.agent.mneme.mneme.store(content, significance=sig, tags=tags)

    def tick(self):
        """Execute one agent tick: apply feedback, process pillars."""
        with self._lock:
            from isonome.types import Feedback, Pillar, Signal
            # DEP-025: this driver advances the agent's tick counter itself, so
            # it must also bind the event attribution before any feedback lands
            # — same order as IsonomeAgent.tick() (increment, bind, record).
            self.agent._tick_count += 1
            self.tick_count += 1
            self.agent.engine.set_event_attribution(
                agent_id=str(self.agent.identity.id),
                agent_tick=self.agent._tick_count,
            )
            axes = list(self.agent.engine._axes.keys())
            for bias_axis, bias_signal in self.bias_axes.items():
                axis_obj = self.agent.engine._axes.get(bias_axis)
                if axis_obj is None:
                    continue
                sig = max(-1.0, min(1.0, bias_signal + random.gauss(0, 0.05)))
                self.agent.engine.apply_feedback(
                    Feedback(
                        source=axis_obj.pillar,
                        tension_axis_id=bias_axis,
                        signal=sig,
                        confidence=0.9,
                        reason="persistent bias (fleet fixture)",
                    )
                )
            # Cross-pillar collision (direction 11 / DEP-048..051): every 5th
            # tick Cognition and Mneme push consolidate_prune in ONE batch, in
            # opposite directions — the pair examples/arbitration_probe.py cell
            # D measures.  The batch keeps the last offer only, so the
            # ArbitrationProbe sees one step, one dropped offer, a phantom
            # FEEDBACK_APPLIED event and a ghost cooldown hit; the conflict
            # detector reports the collision as a conflict of intensity 0.14
            # although the axis only moved by the last offer's step.
            if self.tick_count % 5 == 0:
                self.agent.engine.apply_feedback_batch([
                    Feedback(
                        source=Pillar.COGNITION,
                        tension_axis_id=ARBITRATION_AXIS,
                        signal=-0.10,
                        confidence=0.7,
                        reason="arbitration fixture (cognition)",
                    ),
                    Feedback(
                        source=Pillar.MNEME,
                        tension_axis_id=ARBITRATION_AXIS,
                        signal=0.30,
                        confidence=0.7,
                        reason="arbitration fixture (mneme)",
                    ),
                ])
            for _ in range(random.randint(1, 3)):
                axis_id = random.choice(axes)
                pillar = self.agent.engine._axes[axis_id].pillar
                signal = random.gauss(0, 0.15)
                signal = max(-1.0, min(1.0, signal))
                fb = Feedback(
                    source=pillar,
                    tension_axis_id=axis_id,
                    signal=signal,
                    confidence=random.uniform(0.3, 0.9),
                    reason="live tick feedback",
                )
                self.agent.engine.apply_feedback(fb)

            if self.tick_count % 10 == 0:
                self.agent._sync_metacognitive_profile()

            if self.tick_count % 15 == 0:
                tasks = [
                    "Analyze the stability of equilibrium convergence",
                    "Debug the memory consolidation threshold",
                    "Research optimal damping parameters",
                    "Deploy the updated calibration model",
                    "Plan the multi-agent coordination strategy",
                    "Write documentation for the attention system",
                ]
                task = Task(description=random.choice(tasks))
                self.agent.submit_task(task)

            # One demo execution batch at tick 5 (credit ledger panel, DEP-041):
            # a one-shot roster so the report ids and the idle-tick credit
            # count stay readable (a second batch would re-credit, and the
            # orchestrator's total_actions counts every action ever registered).
            if self.tick_count == 5 and not self._demo_executed:
                self._demo_executed = True
                self._register_demo_actions()
                self.agent.send_signal(
                    Signal(source=Pillar.COGNITION, target=Pillar.PRAXIS,
                           kind="execute_pending", payload={})
                )

            for pillar in self.agent._pillar_map.values():
                pillar.process_queued()

            # Framework step 5 of IsonomeAgent.tick(): process execution
            # outcomes (calibrator feed, default adaptation, task-type
            # recording).  This driver advances the tick counter itself and
            # bypasses agent.tick(), so without this call the credit ledger
            # panel would have nothing to measure and no report would ever be
            # consumed.
            self.agent._process_execution_outcomes()

            self.agent._dashboard_safety_probe.sample_tick()

    def get_state(self) -> dict:
        with self._lock:
            return extract_agent_state(self.agent)


# ── Fleet view (direction 4 / DEP-011 read-only phase) ───────────
#
# The dashboard is the framework's only cross-agent surface, so it carries
# the first *read-only* fleet view. Per research/multi-agent-equilibrium.md:
#   * observation is not coupling — coupling_w is 0.0 and no agent's error
#     term is touched, so the view cannot change behaviour;
#   * a plain fleet mean is a rank-1 projector that hides a stuck agent, so
#     the mean is reported for contrast only and selection uses a weighted
#     slow-mode axis subset (lowest mean reversal rate) plus per-axis spread
#     and worst-agent attribution;
#   * robustness and settling speed are separate claims — both are measured
#     (fleet mean stress vs worst single-agent stress, and per-agent settled
#     streaks).

FLEET_COUPLING_W = 0.0
FLEET_STUCK_STRESS = 0.15   # agent stress at/above which it is "not settled"
FLEET_HIDDEN_GAP = 0.10     # mean-vs-worst gap that counts as a hidden outlier
#: Viability bound for the shared medium: |deviation| = 1.0 means the axis is
#: pinned on one of its poles (positions live in [-1, 1]).  Ω_a = mean|dev|/1.0
#: so Ω_a >= 1.0 only when every member is pinned; that is a load reading, not
#: a direction.  Same default the framework FleetTensionView uses.
FLEET_ENVELOPE = 1.0


def _fleet_row(agent: IsonomeAgent) -> dict[str, Any]:
    """Lightweight per-agent row for the fleet aggregate (no mutation)."""
    engine = agent.engine
    vt = engine._velocity_tracker
    axes: dict[str, dict[str, float]] = {}
    rates: dict[str, float] = {}
    for axis_id, axis in engine._axes.items():
        axes[axis_id] = {
            "position": float(axis.position),
            "default_position": float(axis.default_position),
            "drift": abs(float(axis.position) - float(axis.default_position)),
        }
        rates[axis_id] = float(vt.get_reversal_rate(axis_id)) if vt is not None else 0.0

    drifts = [a["drift"] for a in axes.values()]
    stress = math.sqrt(sum(d * d for d in drifts) / len(drifts)) if drifts else 0.0
    worst_axis = max(axes, key=lambda k: axes[k]["drift"]) if axes else None
    return {
        "agent_id": str(agent.identity.id),
        "name": agent.identity.name,
        "tick_count": agent._tick_count,
        "lifecycle": agent.lifecycle.value,
        "stress": stress,
        "worst_axis": worst_axis,
        "worst_drift": axes[worst_axis]["drift"] if worst_axis else 0.0,
        "axes": axes,
        "reversal_rates": rates,
        "settled": stress < FLEET_STUCK_STRESS,
    }



def extract_descriptor_state(
    agents: list[IsonomeAgent],
    *,
    axis_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Context-plane publication view: one AgentDescriptor per agent (DEP-017 P1).

    Pure read: builds a bounded ``AgentDescriptor`` per agent, serialises it,
    and checks the contract from the outside — wire size against the 512 B
    ceiling, an actual ``from_bytes`` decode, and equivalence of
    ``FleetTensionView.from_descriptors`` against ``FleetTensionView.from_agents``
    on the same agents and the same axis weights.  The dashboard only *reads*
    the contract: nothing here publishes, no agent state is mutated and
    ``coupling_w`` stays 0.0.

    Honest labels: ``publish_age_s`` is the descriptor's ``anchor_age_s``,
    which ``AgentDescriptor.from_agent`` derives from ``state.last_active`` —
    the age since the agent last ticked, not the age of a maintenance action.
    ``bytes_with_weights`` is the same descriptor re-built with the fleet's
    slow-mode weight table carried as ``slow_weights`` (a uniform 1/n probe
    table when the caller supplies none, so the ceiling cost of the field is
    always visible); the contract carries them but ``FleetTensionView`` never
    applies them as ``axis_weights``.
    """
    from isonome.equilibrium.descriptor import (
        DESCRIPTOR_MAX_BYTES,
        DESCRIPTOR_VERSION,
        AgentDescriptor,
    )

    weights = dict(axis_weights or {})
    rows: list[dict[str, Any]] = []
    descriptors: list[AgentDescriptor] = []
    missing: list[str] = []
    over_ceiling: list[str] = []
    total_bytes = 0
    total_snapshot_bytes = 0
    max_bytes = 0
    min_headroom = DESCRIPTOR_MAX_BYTES
    all_decode_ok = True
    all_reencode_ok = True

    for agent in agents:
        name = agent.identity.name
        agent_id = str(agent.identity.id)
        try:
            descriptor = AgentDescriptor.from_agent(agent)
            payload = descriptor.to_bytes()
        except ValueError as exc:
            missing.append(name)
            rows.append(
                {
                    "name": name,
                    "agent_id": agent_id,
                    "published": False,
                    "error": str(exc),
                }
            )
            continue

        descriptors.append(descriptor)
        try:
            decoded = AgentDescriptor.from_bytes(payload)
            decode_ok = bool(decoded == descriptor)
            reencode_ok = bool(decoded.to_bytes() == payload)
        except ValueError as exc:  # pragma: no cover - contract violation
            decode_ok = False
            reencode_ok = False
            rows_error = str(exc)
        else:
            rows_error = None

        snapshot_bytes = None
        try:
            snap = agent.engine.snapshot(agent_id=agent_id, trigger="dashboard")
            snapshot_bytes = len(snap.model_dump_json())
        except Exception:  # noqa: BLE001 - snapshot size is a diagnostic only
            snapshot_bytes = None

        probe_weights = dict(weights) or {
            axis_id: 1.0 / max(1, len(descriptor.positions))
            for axis_id in descriptor.positions
        }
        bytes_with_weights = None
        try:
            bytes_with_weights = len(
                AgentDescriptor.from_agent(agent, slow_weights=probe_weights).to_bytes()
            )
        except ValueError:
            bytes_with_weights = None

        n_bytes = len(payload)
        total_bytes += n_bytes
        if snapshot_bytes is not None:
            total_snapshot_bytes += snapshot_bytes
        max_bytes = max(max_bytes, n_bytes)
        min_headroom = min(min_headroom, DESCRIPTOR_MAX_BYTES - n_bytes)
        all_decode_ok = all_decode_ok and decode_ok
        all_reencode_ok = all_reencode_ok and reencode_ok
        if n_bytes > DESCRIPTOR_MAX_BYTES:  # pragma: no cover - to_bytes raises
            over_ceiling.append(name)

        rows.append(
            {
                "name": name,
                "agent_id": descriptor.agent_id,
                "published": True,
                "tick": descriptor.tick,
                "n_axes": len(descriptor.positions),
                "n_pillars": len(descriptor.pillars or {}),
                "flags": sorted(descriptor.flags),
                "has_slow_weights": descriptor.slow_weights is not None,
                "bytes": n_bytes,
                "headroom": DESCRIPTOR_MAX_BYTES - n_bytes,
                "bytes_with_weights": bytes_with_weights,
                "snapshot_bytes": snapshot_bytes,
                "ratio_vs_snapshot": (
                    round(snapshot_bytes / n_bytes, 2)
                    if snapshot_bytes and n_bytes
                    else None
                ),
                "id_bytes": len(descriptor.agent_id.encode("utf-8")),
                "publish_age_s": round(float(descriptor.anchor_age_s), 3),
                "decode_ok": decode_ok,
                "reencode_identical": reencode_ok,
                "axis_ids_sorted": list(descriptor.axis_ids)
                == sorted(descriptor.positions),
                "error": rows_error,
            }
        )

    equivalence: dict[str, Any] = {
        "from_descriptors": bool(descriptors),
        "checks": {},
        "agrees": 0,
        "n_checks": 0,
    }
    summary_bytes = None
    total_snapshot_json = total_snapshot_bytes
    if descriptors:
        try:
            view_snap = FleetTensionView.from_agents(
                agents,
                coupling_w=FLEET_COUPLING_W,
                envelope=FLEET_ENVELOPE,
                axis_weights=weights,
            ).summary()
            view_desc = FleetTensionView.from_descriptors(
                descriptors,
                coupling_w=FLEET_COUPLING_W,
                envelope=FLEET_ENVELOPE,
                axis_weights=weights,
            ).summary()
            summary_bytes = len(json.dumps(view_snap, default=str))

            def _worst(summary: dict[str, Any]) -> str | None:
                per_agent = summary["stress"]["per_agent"]
                if not per_agent:
                    return None
                return max(per_agent, key=lambda k: per_agent[k])

            snap_omega = max(
                (float(v.get("medium_saturation", 0.0)) for v in view_snap["per_axis"].values()),
                default=0.0,
            )
            desc_omega = max(
                (float(v.get("medium_saturation", 0.0)) for v in view_desc["per_axis"].values()),
                default=0.0,
            )
            snap_axes = view_snap["per_axis"]
            desc_axes = view_desc["per_axis"]
            per_axis_ok = set(snap_axes) == set(desc_axes) and all(
                abs(
                    float(snap_axes[a].get("medium_saturation", 0.0))
                    - float(desc_axes[a].get("medium_saturation", 0.0))
                )
                <= 1e-9
                for a in snap_axes
            )
            checks = {
                "mean_stress": abs(
                    float(view_snap["stress"]["mean_stress"])
                    - float(view_desc["stress"]["mean_stress"])
                )
                <= 1e-9,
                "worst_stress": abs(
                    float(view_snap["stress"]["worst_stress"])
                    - float(view_desc["stress"]["worst_stress"])
                )
                <= 1e-9,
                "weighted_deviation": abs(
                    float(view_snap["weighted_deviation"])
                    - float(view_desc["weighted_deviation"])
                )
                <= 1e-9,
                "max_medium_saturation": abs(snap_omega - desc_omega) <= 1e-9,
                "worst_agent": _worst(view_snap) == _worst(view_desc),
                "per_axis_omega": per_axis_ok,
            }
            equivalence = {
                "from_descriptors": True,
                "checks": checks,
                "agrees": sum(1 for v in checks.values() if v),
                "n_checks": len(checks),
            }
        except Exception as exc:  # noqa: BLE001 - surfaced in the panel
            equivalence = {
                "from_descriptors": False,
                "checks": {},
                "agrees": 0,
                "n_checks": 0,
                "error": str(exc),
            }

    return {
        "source": "isonome.equilibrium.descriptor.AgentDescriptor",
        "wire_format": f"IDSC v{DESCRIPTOR_VERSION}",
        "version": DESCRIPTOR_VERSION,
        "ceiling_bytes": DESCRIPTOR_MAX_BYTES,
        "applied_as_axis_weights": False,
        "note": (
            "bounded publication contract (DEP-017 P1): the control plane may "
            "read only this record. to_bytes() raises over the ceiling rather "
            "than truncating; slow_weights are carried, never applied as "
            "axis_weights. publish_age_s is time since the agent last ticked "
            "(from state.last_active), not time since last consolidation"
        ),
        "n_agents": len(rows),
        "published": len(descriptors),
        "missing": missing,
        "over_ceiling": over_ceiling,
        "total_bytes": total_bytes,
        "max_bytes": max_bytes,
        "min_headroom": min_headroom if descriptors else None,
        "snapshot_bytes": total_snapshot_json if total_snapshot_json else None,
        "summary_bytes": summary_bytes,
        "ratio_vs_snapshot": (
            round(total_snapshot_json / total_bytes, 2)
            if total_bytes and total_snapshot_json
            else None
        ),
        "ratio_vs_summary": (
            round(summary_bytes / total_bytes, 2)
            if total_bytes and summary_bytes
            else None
        ),
        "round_trip_ok": bool(descriptors) and all_decode_ok and all_reencode_ok,
        "equivalence": equivalence,
        "agents": rows,
    }


# ── Fleet cut: the logical time a fleet reading was taken at (DEP-026) ───
#
# DEP-026 measured that a fleet aggregate carried no logical time: the members
# were read at different ticks (12/10/4 → skew 8) while the only timestamp on
# a member was read time (µs skew), so nothing in the payload could say the
# aggregate mixed ticks.  iteration-052 added TensionSnapshot.tick and
# FleetTensionView.cut(); the fleet payload now carries that label.
#
# The self-test measures the *contract* on throwaway fleets — behaviour, not
# signatures — so the badge flips if the framework ever stops labelling the
# cut: an uneven fleet must report skew 8 / mixed True, an even one skew 0 /
# mixed False, a bare engine snapshot must be reported as an incomplete cut
# (never silently counted as tick 0), and the aggregate arithmetic must not
# move when the ticks are stripped.  The live numbers come from the fleet
# being displayed, so the skew shown is the reader's own.

#: Field names a member snapshot may carry the agent tick under.
CUT_TICK_FIELD_NAMES = ("tick", "agent_tick", "tick_count")

_FLEET_CUT_SELF_TEST_CACHE: dict[str, Any] | None = None


def _tick_throwaway_agent(agent: IsonomeAgent, ticks: int, seed: int = 0) -> None:
    """Tick a throwaway agent ``ticks`` times with deterministic feedback.

    Mirrors ``examples/distributed_semantics_probe.py::walk`` so the self-test
    measures the same workload the framework's own probe does.
    """
    from isonome.types import Feedback, Pillar

    axis_ids = sorted(agent.engine._axes.keys())
    for t in range(ticks):
        for i, axis_id in enumerate(axis_ids):
            signal = ((t * 7 + i * 3 + seed) % 11 - 5) / 5.0 * 0.4
            agent.engine.apply_feedback(
                Feedback(
                    source=Pillar.COGNITION,
                    tension_axis_id=axis_id,
                    signal=signal,
                    reason="fleet cut self-test",
                )
            )
        agent.tick()


def _fleet_cut_self_test(refresh: bool = False) -> dict[str, Any]:
    """Measure the fleet cut contract (DEP-026) on throwaway fleets.

    Cells (all behavioural):
    * ``snapshot_has_tick`` — a member snapshot can carry the agent tick at all;
    * ``skew_matches_tick_skew`` — a fleet ticked 12/10/4 reports skew 8;
    * ``even_is_simultaneous`` — an evenly ticked fleet reports skew 0 / mixed
      False, so ``mixed`` is a measurement and not a constant;
    * ``summary_cut_present`` — ``cut()`` is also under ``summary()["cut"]``;
    * ``descriptor_cut_agrees`` — the bounded-descriptor path reports the same
      cut as the agent path (the projection keeps the tick);
    * ``bare_is_incomplete`` — a snapshot built straight off an engine carries
      no tick and is reported missing, never counted as tick 0;
    * ``arithmetic_unchanged_without_ticks`` — stripping the ticks moves no
      aggregate number (the cut is read-only).
    """
    global _FLEET_CUT_SELF_TEST_CACHE
    if _FLEET_CUT_SELF_TEST_CACHE is not None and not refresh:
        return _FLEET_CUT_SELF_TEST_CACHE

    from isonome.equilibrium.descriptor import AgentDescriptor
    from isonome.types import TensionSnapshot

    plan = (12, 10, 4)
    agents = [_fresh_agent(f"cut-{i}") for i in range(len(plan))]
    for i, (agent, n) in enumerate(zip(agents, plan)):
        _tick_throwaway_agent(agent, n, seed=i)

    view = FleetTensionView.from_agents(agents)
    cut = view.cut()
    snapshot_fields = sorted(TensionSnapshot.model_fields)

    res: dict[str, Any] = {
        "plan": list(plan),
        "snapshot_fields": snapshot_fields,
        "snapshot_has_tick": any(f in snapshot_fields for f in CUT_TICK_FIELD_NAMES),
        "member_tick_counts": [a.tick_count for a in agents],
        "member_snapshot_ticks": [getattr(s, "tick", None) for s in view.snapshots],
        "cut": cut,
        "skew_matches_tick_skew": bool(
            cut.get("skew") == (max(plan) - min(plan))
            and cut.get("min_tick") == min(plan)
            and cut.get("max_tick") == max(plan)
            and cut.get("mixed") is True
            and cut.get("complete") is True
        ),
        "summary_cut_present": view.summary().get("cut") == cut,
    }

    # The same reading taken at one tick: skew 0, mixed False.
    even_agents = [_fresh_agent(f"cut-even-{i}") for i in range(len(plan))]
    for i, agent in enumerate(even_agents):
        _tick_throwaway_agent(agent, 6, seed=i)
    even_cut = FleetTensionView.from_agents(even_agents).cut()
    res["even_cut"] = {
        k: even_cut.get(k) for k in ("min_tick", "max_tick", "skew", "mixed", "complete")
    }
    res["even_is_simultaneous"] = bool(
        even_cut.get("skew") == 0
        and even_cut.get("mixed") is False
        and even_cut.get("complete") is True
    )

    # The bounded descriptor projection must keep the tick (DEP-017 P1).
    descriptors = [AgentDescriptor.from_agent(a) for a in agents]
    desc_cut = FleetTensionView.from_descriptors(descriptors).cut()
    res["descriptor_cut_agrees"] = desc_cut == cut

    # A snapshot built straight off an engine has no tick: the engine cannot
    # know the agent tick, its own counter is the event ordinal (DEP-025).
    bare = agents[0].engine.snapshot(agent_id=str(agents[0].identity.id))
    bare_cut = FleetTensionView(snapshots=(bare,), envelope=FLEET_ENVELOPE).cut()
    res["bare_snapshot_tick"] = getattr(bare, "tick", None)
    res["bare_cut"] = {
        k: bare_cut.get(k)
        for k in ("min_tick", "max_tick", "skew", "mixed", "complete", "missing_tick")
    }
    res["bare_is_incomplete"] = bool(
        res["bare_snapshot_tick"] is None
        and bare_cut.get("complete") is False
        and bare_cut.get("skew") is None
        and bool(bare_cut.get("missing_tick"))
    )

    # Read-only: no aggregate number may move when the ticks are stripped.
    stripped = FleetTensionView(
        snapshots=tuple(s.model_copy(update={"tick": None}) for s in view.snapshots),
        coupling_w=view.coupling_w,
        envelope=view.envelope,
        axis_weights=view.axis_weights,
    )
    res["weighted_deviation_with_ticks"] = float(view.weighted_deviation())
    res["weighted_deviation_stripped"] = float(stripped.weighted_deviation())
    res["arithmetic_unchanged_without_ticks"] = bool(
        abs(res["weighted_deviation_with_ticks"] - res["weighted_deviation_stripped"])
        <= 1e-12
        and abs(
            float(view.summary()["stress"]["mean_stress"])
            - float(stripped.summary()["stress"]["mean_stress"])
        )
        <= 1e-12
    )

    res["passed"] = bool(
        res["snapshot_has_tick"]
        and res["skew_matches_tick_skew"]
        and res["summary_cut_present"]
        and res["even_is_simultaneous"]
        and res["descriptor_cut_agrees"]
        and res["bare_is_incomplete"]
        and res["arithmetic_unchanged_without_ticks"]
    )
    _FLEET_CUT_SELF_TEST_CACHE = res
    return res


def extract_fleet_state(
    agents: list[IsonomeAgent],
    history: dict[str, list[float]] | None = None,
    settling: dict[str, dict[str, Any]] | None = None,
    *,
    include_descriptors: bool = True,
) -> dict[str, Any]:
    """Aggregate a read-only fleet view over several real agents.

    Pure read: never mutates an agent and never feeds one agent's state into
    another's controller (``coupling_w`` = 0.0).
    """
    rows = [_fleet_row(a) for a in agents]
    axis_ids = list(rows[0]["axes"].keys()) if rows else []
    n = len(rows)

    ids = [r["agent_id"] for r in rows]
    ids_ok = bool(rows) and all(ids) and len(ids) == len(set(ids))

    agent_stresses = [r["stress"] for r in rows]
    mean_stress = sum(agent_stresses) / n if n else 0.0
    worst_idx = max(range(n), key=lambda i: agent_stresses[i]) if n else None
    worst_stress = agent_stresses[worst_idx] if worst_idx is not None else 0.0

    stuck = [r["name"] for r in rows if r["stress"] >= FLEET_STUCK_STRESS]
    hidden_gap = worst_stress - mean_stress
    # `mean_hides_worst` is the gap rule (a bool, matching the framework's
    # FleetTensionView stress flag); `hidden_outlier` also fires when the mean
    # is below the stuck threshold while the worst agent is above it.
    mean_hides_worst = bool(n) and hidden_gap >= FLEET_HIDDEN_GAP
    hidden_outlier = bool(
        n and (
            (worst_stress >= FLEET_STUCK_STRESS and mean_stress < FLEET_STUCK_STRESS)
            or mean_hides_worst
        )
    )

    # Slow-mode selection: lowest mean reversal rates (fast/oscillating axes
    # are the ones a shared aggregate must NOT be dominated by).
    per_axis: dict[str, dict[str, Any]] = {}
    for axis_id in axis_ids:
        positions = [r["axes"][axis_id]["position"] for r in rows]
        drifts = [r["axes"][axis_id]["drift"] for r in rows]
        w_i = max(range(n), key=lambda i: drifts[i]) if n else None
        mean_rate = (
            sum(r["reversal_rates"].get(axis_id, 0.0) for r in rows) / n if n else 0.0
        )
        per_axis[axis_id] = {
            "mean_position": sum(positions) / n if n else 0.0,
            "min_position": min(positions) if positions else 0.0,
            "max_position": max(positions) if positions else 0.0,
            "spread": (max(positions) - min(positions)) if positions else 0.0,
            "mean_drift": sum(drifts) / n if n else 0.0,
            "worst_drift": drifts[w_i] if w_i is not None else 0.0,
            "worst_agent": rows[w_i]["name"] if w_i is not None else None,
            "worst_agent_id": rows[w_i]["agent_id"] if w_i is not None else None,
            "hidden_drift": (drifts[w_i] - sum(drifts) / n) if (w_i is not None and n) else 0.0,
            "mean_reversal_rate": mean_rate,
        }

    # ── framework surface: consume isonome.equilibrium.fleet.FleetTensionView ──
    # Since iteration-038 the framework owns the fleet aggregate (Ω medium
    # saturation, signed fleet_deviation, slow-mode weighted deviation,
    # reciprocal identity health).  Since iteration-047 it also owns the
    # slow-mode *selection* (DEP-013): the median reversal-rate split and the
    # 1/(1+rate) weights live in isonome.equilibrium.slow_mode and the view
    # derives them itself (derive_weights=True).  The dashboard no longer
    # re-implements the cut, so the two surfaces cannot disagree — the old
    # upper-median cut here selected 5-7 of 8 axes on distinct rates and 8/8 on
    # a clean 4/4 split (examples/slow_mode_probe.py control).
    _view = FleetTensionView.from_agents(
        agents,
        coupling_w=FLEET_COUPLING_W,
        envelope=FLEET_ENVELOPE,
        derive_weights=True,
    )
    _selection = _view.slow_mode
    selected = list(_selection.selected) if _selection is not None else []
    median_rate = _selection.median_rate if _selection is not None else 0.0
    for a in axis_ids:
        per_axis[a]["selected"] = a in set(selected)
        per_axis[a]["slow_weight"] = (
            float(_selection.weights.get(a, 0.0)) if _selection is not None else 0.0
        )
    framework_view = _view.summary()
    fw_axes = framework_view["per_axis"]
    for a in axis_ids:
        fa = fw_axes.get(a, {})
        per_axis[a]["fleet_deviation"] = float(fa.get("fleet_deviation", 0.0))
        per_axis[a]["medium_saturation"] = float(fa.get("medium_saturation", 0.0))
        per_axis[a]["saturation_exceeded"] = bool(fa.get("saturation_exceeded", False))

    fw_stress = framework_view["stress"]
    fw_reciprocal = framework_view["reciprocal"]

    # Cut (DEP-026): which ticks this aggregate mixes.  The live check is that
    # the ticks the cut reports are the same numbers the per-agent rows carry —
    # if the two surfaces ever disagree the panel says so instead of picking one.
    fw_cut = framework_view.get("cut") or {}
    cut_members = dict(fw_cut.get("members") or {})
    row_ticks = {r["agent_id"]: int(r["tick_count"]) for r in rows}
    cut_member_ticks_agree = bool(
        cut_members and all(row_ticks.get(label) == t for label, t in cut_members.items())
    )
    # Worst-agent id from the framework is the label of the max-stress snapshot:
    # compare it against the dashboard's worst_agent_id (both are agent ids).
    fw_worst_agent = None
    if fw_stress["per_agent"]:
        fw_worst_agent = max(fw_stress["per_agent"],
                             key=lambda k: fw_stress["per_agent"][k])
    per_axis_worst_agrees = all(
        abs(float(fw_axes.get(a, {}).get("worst_deviation", 0.0))
            - float(per_axis[a]["worst_drift"])) <= 1e-9
        for a in axis_ids
    )
    framework = {
        "source": "isonome.equilibrium.fleet.FleetTensionView",
        "mode": framework_view["mode"],
        "behaviour_changes": framework_view["behaviour_changes"],
        "coupling_w": float(framework_view["coupling_w"]),
        "envelope": FLEET_ENVELOPE,
        "n_snapshots": framework_view["n_snapshots"],
        "weights_source": framework_view["weights_source"],
        "plain_mean_equivalent": framework_view["plain_mean_equivalent"],
        "weighted_deviation": float(framework_view["weighted_deviation"]),
        "max_medium_saturation": max(
            (per_axis[a]["medium_saturation"] for a in axis_ids), default=0.0
        ),
        "saturation_exceeded_axes": framework_view["diagnostics"][
            "saturation_exceeded_axes"
        ],
        "hidden_outlier_axes": framework_view["diagnostics"]["hidden_outlier_axes"],
        "missing_axis_contributors": framework_view["diagnostics"][
            "missing_axis_contributors"
        ],
        "stress": {
            "mean_stress": float(fw_stress["mean_stress"]),
            "worst_stress": float(fw_stress["worst_stress"]),
            "worst_agent_id": fw_worst_agent,
            "hidden_gap": float(fw_stress["hidden_gap"]),
            "mean_hides_worst": bool(fw_stress["mean_hides_worst"]),
            "per_agent": dict(fw_stress["per_agent"]),
        },
        # DEP-026: the logical-time label of this reading (FleetTensionView.cut)
        # and the contract self-test that keeps the label honest.
        "cut": fw_cut,
        "cut_self_test": _fleet_cut_self_test(),
        "cut_member_ticks_agree": cut_member_ticks_agree,
        "reciprocal": {
            "n_agents": fw_reciprocal["n_agents"],
            "reciprocal": float(fw_reciprocal["reciprocal"]),
            "agent_ids_unique": bool(fw_reciprocal["agent_ids_unique"]),
            "unidentified_snapshots": fw_reciprocal["unidentified_snapshots"],
            "skipped_agents": fw_reciprocal["skipped_agents"],
            "stale_dropped": fw_reciprocal["stale_dropped"],
        },
        "agreement": {
            "mean_stress": bool(abs(float(fw_stress["mean_stress"]) - mean_stress) <= 1e-9),
            "worst_stress": bool(abs(float(fw_stress["worst_stress"]) - worst_stress) <= 1e-9),
            "worst_agent": bool(n == 0 or fw_worst_agent == (
                rows[worst_idx]["agent_id"] if worst_idx is not None else None
            )),
            "per_axis_worst": bool(per_axis_worst_agrees),
        },
        "phase1": {
            "status": "descriptive_only",
            "predicts_next_oscillator": False,
            "note": (
                "measured in iteration-038: the fleet view's worst-agent pick "
                "agrees with argmin health_score on 100% of windows and is "
                "anti-predictive of the next oscillator (0.20-0.21 vs 0.33 "
                "chance); this is a current-state diagnostic, not a forecast"
            ),
        },
    }

    descriptors_block = (
        extract_descriptor_state(
            agents, axis_weights={a: per_axis[a]["slow_weight"] for a in axis_ids}
        )
        if include_descriptors
        else None
    )

    return {
        "mode": "observation_only",
        "coupling_w": FLEET_COUPLING_W,
        "behaviour_changes": False,
        "note": (
            "read-only fleet view: coupling_w=0.0, no agent's error term is "
            "driven by another agent; plain mean reported for contrast only"
        ),
        "n_agents": n,
        "axes": axis_ids,
        "agent_ids_unique": ids_ok,
        "duplicate_agent_ids": bool(rows) and not ids_ok,
        "thresholds": {
            "stuck_stress": FLEET_STUCK_STRESS,
            "hidden_gap": FLEET_HIDDEN_GAP,
            "median_reversal_rate": median_rate,
            "envelope": FLEET_ENVELOPE,
        },
        "agents": rows,
        "per_axis": per_axis,
        "selected_axes": selected,
        "fleet_mean_stress": mean_stress,
        "worst_agent_stress": worst_stress,
        "worst_agent": rows[worst_idx]["name"] if worst_idx is not None else None,
        "worst_agent_id": rows[worst_idx]["agent_id"] if worst_idx is not None else None,
        "hidden_outlier": hidden_outlier,
        "hidden_gap": hidden_gap,
        "mean_hides_worst": mean_hides_worst,
        "framework": framework,
        "slow_mode": _selection.summary() if _selection is not None else None,
        "descriptors": descriptors_block,
        "stuck_agents": stuck,
        "n_stuck": len(stuck),
        "settled_agents": [r["name"] for r in rows if r["stress"] < FLEET_STUCK_STRESS],
        "settling": settling or {},
        "history": history or {"mean_stress": [], "worst_stress": []},
    }


class Fleet:
    """Several real LiveAgents ticked together behind a read-only fleet view.

    Member 2 carries a persistent bias on one axis so the fleet contains a
    genuinely stuck agent — the mean is allowed to hide it, the per-axis
    worst-agent attribution is not.
    """

    def __init__(self, size: int = 3, bias_axis: str = "explore_exploit",
                 bias_signal: float = 0.9):
        self.size = max(1, int(size))
        self.bias_axis = bias_axis
        self.members: list[LiveAgent] = []
        for i in range(self.size):
            bias = {bias_axis: bias_signal} if (i == 1 and self.size >= 2) else None
            self.members.append(LiveAgent(name=f"fleet-agent-{i + 1}", bias_axes=bias))
        self._lock = threading.Lock()
        self.history: dict[str, list[float]] = {"mean_stress": [], "worst_stress": []}
        self.settled_streaks: dict[str, int] = {
            m.agent.identity.name: 0 for m in self.members
        }
        self.tick_count = 0

    def _settling_payload(self, state: dict[str, Any]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for row in state["agents"]:
            out[row["name"]] = {
                "settled": row["stress"] < FLEET_STUCK_STRESS,
                "settled_ticks": self.settled_streaks.get(row["name"], 0),
            }
        return out

    def tick(self) -> None:
        with self._lock:
            for member in self.members:
                member.tick()
            state = extract_fleet_state(
                [m.agent for m in self.members], include_descriptors=False
            )
            for row in state["agents"]:
                name = row["name"]
                if row["stress"] < FLEET_STUCK_STRESS:
                    self.settled_streaks[name] = self.settled_streaks.get(name, 0) + 1
                else:
                    self.settled_streaks[name] = 0
            self.history["mean_stress"].append(round(state["fleet_mean_stress"], 4))
            self.history["worst_stress"].append(round(state["worst_agent_stress"], 4))
            self.history["mean_stress"] = self.history["mean_stress"][-60:]
            self.history["worst_stress"] = self.history["worst_stress"][-60:]
            self.tick_count += 1

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            state = extract_fleet_state([m.agent for m in self.members])
            state["settling"] = self._settling_payload(state)
            state["history"] = {
                "mean_stress": list(self.history["mean_stress"]),
                "worst_stress": list(self.history["worst_stress"]),
            }
            state["fleet_tick"] = self.tick_count
            return state


# ── HTTP Handler ─────────────────────────────────────────────────

class DashboardHandler(SimpleHTTPRequestHandler):
    """Serves dashboard files and API endpoints."""

    live: LiveAgent | None = None
    fleet: "Fleet | None" = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(Path(__file__).parent), **kwargs)

    def do_GET(self):
        if self.path == "/api/state":
            self._serve_state()
        elif self.path == "/api/fleet":
            self._serve_fleet()
        elif self.path == "/sim" or self.path == "/sim/":
            self.path = "/sim.html"
            super().do_GET()
        elif self.path == "/api/sim/stream":
            self._proxy_mjpeg()
        elif self.path.startswith("/api/sim/snapshot"):
            self._snapshot_mjpeg()
        elif self.path == "/" or self.path == "/index.html":
            self.path = "/index.html"
            super().do_GET()
        else:
            super().do_GET()

    def do_POST(self):
        if self.path == "/api/upload-urdf":
            self._upload_urdf()
        else:
            self.send_response(404)
            self.end_headers()

    def _serve_state(self):
        """Return current agent state as JSON."""
        try:
            if self.live is not None:
                state = self.live.get_state()
            else:
                state = {"error": "No agent configured"}

            payload = json.dumps(state, default=str).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(payload)
        except Exception as e:
            payload = json.dumps({"error": str(e)}).encode()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)

    def _serve_fleet(self):
        """Return the read-only fleet view as JSON."""
        try:
            if self.fleet is not None:
                state = self.fleet.get_state()
            else:
                state = {"error": "No fleet configured"}

            payload = json.dumps(state, default=str).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(payload)
        except Exception as e:
            payload = json.dumps({"error": str(e)}).encode()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    def log_message(self, format, *args):
        """Suppress default logging."""
        pass

    # ── Sim Scaffold Handlers ────────────────────────────────────

    def _upload_urdf(self) -> None:
        """Handle URDF or ZIP upload, extract, return path."""
        try:
            content_type = self.headers.get("Content-Type", "")
            if not content_type.startswith("multipart/form-data"):
                self._send_json({"error": "Expected multipart/form-data"}, 400)
                return

            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)

            # Parse multipart using stdlib email parser
            msg = BytesParser(policy=default).parsebytes(
                b"Content-Type: " + content_type.encode() + b"\n\n" + body
            )

            file_bytes = None
            filename = None
            for part in msg.iter_parts():
                if part.get_filename():
                    file_bytes = part.get_payload(decode=True)
                    filename = part.get_filename()
                    break

            if file_bytes is None or filename is None:
                self._send_json({"error": "No file found in upload"}, 400)
                return

            # Save to temp dir
            upload_path = SIM_UPLOAD_DIR / filename
            upload_path.write_bytes(file_bytes)

            # If ZIP, extract
            if filename.lower().endswith(".zip"):
                extract_dir = SIM_UPLOAD_DIR / filename[:-4]
                extract_dir.mkdir(exist_ok=True)
                with zipfile.ZipFile(upload_path, "r") as zf:
                    zf.extractall(extract_dir)
                # Find URDF inside
                urdf_files = list(extract_dir.rglob("*.urdf"))
                if not urdf_files:
                    self._send_json({"error": "No .urdf found in ZIP archive"}, 400)
                    return
                urdf_path = urdf_files[0]
            else:
                urdf_path = upload_path

            self._send_json({"ok": True, "path": str(urdf_path)})

        except Exception as exc:
            self._send_json({"error": str(exc)}, 500)

    def _proxy_mjpeg(self) -> None:
        """Proxy MJPEG stream from Isaac Sim / mock bridge."""
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(5.0)
            sock.connect((MJPEG_PROXY_HOST, MJPEG_PROXY_PORT))

            # Request the MJPEG stream
            request = (
                f"GET / HTTP/1.1\r\n"
                f"Host: {MJPEG_PROXY_HOST}:{MJPEG_PROXY_PORT}\r\n"
                f"Connection: close\r\n\r\n"
            )
            sock.sendall(request.encode())

            # Read response headers
            header_data = b""
            while b"\r\n\r\n" not in header_data:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                header_data += chunk

            # Extract Content-Type from proxied response
            headers_end = header_data.find(b"\r\n\r\n")
            proxied_headers = header_data[:headers_end].decode("utf-8", errors="ignore")

            content_type = "multipart/x-mixed-replace; boundary=frame"
            for line in proxied_headers.split("\r\n"):
                if line.lower().startswith("content-type:"):
                    content_type = line.split(":", 1)[1].strip()
                    break

            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            # Forward any remaining body data from headers read
            body_remainder = header_data[headers_end + 4:]
            if body_remainder:
                self.wfile.write(body_remainder)

            # Stream the rest
            while True:
                chunk = sock.recv(8192)
                if not chunk:
                    break
                self.wfile.write(chunk)

        except (socket.error, ConnectionRefusedError) as exc:
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps({"error": f"Sim bridge unavailable: {exc}"}).encode())
        except Exception as exc:
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps({"error": str(exc)}).encode())
        finally:
            try:
                sock.close()
            except Exception:
                pass

    def _snapshot_mjpeg(self) -> None:
        """Read one frame from the MJPEG stream and return it as a single JPEG."""
        sock = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(3.0)
            sock.connect((MJPEG_PROXY_HOST, MJPEG_PROXY_PORT))

            request = (
                f"GET / HTTP/1.1\r\n"
                f"Host: {MJPEG_PROXY_HOST}:{MJPEG_PROXY_PORT}\r\n"
                f"Connection: close\r\n\r\n"
            )
            sock.sendall(request.encode())

            # Read until we find the first JPEG frame
            data = b""
            jpeg = None
            while jpeg is None:
                chunk = sock.recv(8192)
                if not chunk:
                    break
                data += chunk
                # Look for JPEG magic start and end markers
                soi = data.find(b"\xff\xd8\xff")
                if soi != -1:
                    eoi = data.find(b"\xff\xd9", soi + 3)
                    if eoi != -1:
                        jpeg = data[soi : eoi + 2]

            if jpeg is None:
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(json.dumps({"error": "No frame available"}).encode())
                return

            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpeg)))
            self.send_header("Cache-Control", "no-cache, no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(jpeg)
        except Exception as exc:
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps({"error": str(exc)}).encode())
        finally:
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass

    def _send_json(self, data: dict, status: int = 200) -> None:
        payload = json.dumps(data, default=str).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(payload)


# ── Live ticker thread ───────────────────────────────────────────

def run_live_ticker(live: LiveAgent, interval: float = 1.0):
    """Background thread that ticks the live agent."""
    while True:
        live.tick()
        time.sleep(interval)


def run_fleet_ticker(fleet: Fleet, interval: float = 1.0):
    """Background thread that ticks every fleet member."""
    while True:
        fleet.tick()
        time.sleep(interval)


# ── Main ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Isonome Framework Dashboard")
    parser.add_argument("--port", type=int, default=8420, help="HTTP port (default: 8420)")
    parser.add_argument("--tick-interval", type=float, default=1.0, help="Agent tick interval in seconds")
    parser.add_argument(
        "--fleet-size",
        type=int,
        default=3,
        help="Number of agents in the read-only fleet view (0 disables; default: 3)",
    )
    parser.add_argument(
        "--attach-safety-filter",
        action="store_true",
        help="Attach a default TensionSafetyFilter (band 0.8, project) to the live agent's "
        "engine so the BAND FILTER section has live numbers (default: off, as in the framework)",
    )
    parser.add_argument(
        "--attach-cooldown",
        action="store_true",
        help="Attach a FeedbackCooldownManager to the live agent's engine so the ARBITRATION "
        "panel's ghost cooldown hit on a dropped offer is visible (default: off, as in the framework)",
    )
    args = parser.parse_args()

    print(f"Starting live agent (tick interval: {args.tick_interval}s)")
    live = LiveAgent()
    if args.attach_safety_filter:
        live.agent.engine.attach_safety_filter(TensionSafetyFilter(band=0.8, mode="project"))
        print("Band safety filter attached to live agent (band 0.8, project)")
    if args.attach_cooldown:
        live.agent.engine._feedback_cooldown = FeedbackCooldownManager()
        print("Feedback cooldown manager attached to live agent (window 5, decay 0.5)")
    DashboardHandler.live = live
    t = threading.Thread(target=run_live_ticker, args=(live, args.tick_interval), daemon=True)
    t.start()
    print("Live ticker running in background")

    if args.fleet_size > 0:
        fleet = Fleet(size=args.fleet_size)
        DashboardHandler.fleet = fleet
        ft = threading.Thread(target=run_fleet_ticker, args=(fleet, args.tick_interval), daemon=True)
        ft.start()
        print(f"Fleet view: {args.fleet_size} agents (read-only, coupling_w={FLEET_COUPLING_W:.2f})")

    server = ThreadingHTTPServer(("0.0.0.0", args.port), DashboardHandler)
    print(f"Dashboard running at http://localhost:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")


if __name__ == "__main__":
    main()
