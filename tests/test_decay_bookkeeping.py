"""Tests for iteration-040: incremental (anchored) Mneme decay bookkeeping.

DEP-015 / knowledge-bank DISCOVERY 2026-12-31: ``MemoryEntry.forget()``
re-applied decay from a fixed anchor (``last_rehearsed``) on every call, so
decay scaled with the number of ``consolidate()`` calls — a per-tick
consolidation loop decayed an entry to the prune threshold in ~3 minutes of
wall time regardless of its half-life.

The fix: ``forget()`` charges only the interval since ``last_decayed`` and
stamps ``last_decayed = t``; ``rehearse()``/``access()`` restart the interval
at the boost time; ``promote()`` preserves it.

The properties pinned here are the ones that make a decay function usable from
a tick loop:
  1. idempotent at a fixed timestamp,
  2. N calls over an interval T equal one call at T (tick-rate independence),
  3. monotone in t,
  4. an out-of-order timestamp never restores strength,
  5. a rehearsal restarts the interval rather than re-charging the gap,
  6. `consolidate(now=...)` is driveable and its per-tick loop equals one shot,
  7. persistence round-trips the anchor and falls back for legacy payloads.
"""

from __future__ import annotations

import itertools
import math

import pytest

from isonome.equilibrium import EquilibriumEngine
from isonome.mneme.hierarchical import HierarchicalMneme, MemoryEntry
from isonome.mneme.pillar import MnemePillar
from isonome.types import AgentIdentity, AgentState

HL = 3600.0
T0 = 1_000_000.0


def _entry(**kw) -> MemoryEntry:
    kw.setdefault("content", "decay probe")
    kw.setdefault("last_rehearsed", T0)
    kw.setdefault("strength", 1.0)
    kw.setdefault("base_half_life", HL)
    return MemoryEntry(**kw)


# ── 1-4: the raw decay function ─────────────────────────────────────


class TestForgetIsIncremental:
    def test_six_calls_at_one_timestamp_do_not_compound(self):
        """DE-015 repro: 6 calls at t0+6h used to give 2^-36 (1.46e-11)."""
        e = _entry()
        t = T0 + 6 * HL
        cur = e
        for _ in range(6):
            cur = cur.forget(t)
        assert cur.strength == pytest.approx(2**-6, rel=1e-12)

    def test_hourly_calls_equal_closed_form(self):
        cur = _entry()
        for i in range(1, 7):
            cur = cur.forget(T0 + i * HL)
        assert cur.strength == pytest.approx(2**-6, rel=1e-12)

    def test_idempotent_at_fixed_timestamp(self):
        a = _entry().forget(T0 + 1800.0)
        b = a.forget(T0 + 1800.0)
        assert b.strength == a.strength
        assert b.last_decayed == a.last_decayed

    @pytest.mark.parametrize("n", [1, 10, 100, 1000])
    def test_n_calls_over_interval_equal_one_call(self, n):
        total = 6 * HL
        cur = _entry()
        for i in range(1, n + 1):
            cur = cur.forget(T0 + total * i / n)
        assert cur.strength == pytest.approx(2**-6, rel=1e-9)

    def test_monotone_in_time(self):
        e = _entry()
        strengths = [e.forget(T0 + k * 600.0).strength for k in range(12)]
        assert all(x > y for x, y in itertools.pairwise(strengths))

    def test_out_of_order_timestamp_does_not_restore_strength(self):
        a = _entry().forget(T0 + 3600.0)
        b = a.forget(T0 + 100.0)
        assert b.strength == a.strength
        assert b.last_decayed == a.last_decayed

    def test_negative_elapsed_at_creation_is_clamped(self):
        # last_rehearsed defaults to time.time(), so forget(created_at) can be
        # a microsecond in the past; that must not raise strength above 1.0.
        e = MemoryEntry(content="x", strength=0.5)
        assert e.forget(e.created_at).strength == pytest.approx(0.5, rel=1e-12)

    def test_half_life_is_a_true_half_life(self):
        e = _entry()
        assert e.forget(T0 + HL).strength == pytest.approx(0.5, rel=1e-12)


class TestBoostRestartsTheInterval:
    def test_rehearse_restarts_decay_interval(self):
        e = _entry().rehearse(current_time=T0 + 900.0)
        assert e.last_decayed == T0 + 900.0
        after = e.forget(T0 + 900.0 + HL)
        # rehearsal_count went 0 -> 1, so the forgetting half-life is 1.5×HL
        assert after.strength == pytest.approx(
            e.strength * 2 ** (-1.0 / 1.5), rel=1e-12
        )

    def test_rehearse_does_not_recharge_the_pre_boost_gap(self):
        # decay to t1, boost, then decay a full (extended) half-life: exactly
        # one halving of the boosted strength, not the t0->t1 gap charged again.
        decayed = _entry().forget(T0 + 900.0)
        boosted = decayed.rehearse(current_time=T0 + 900.0)
        final = boosted.forget(T0 + 900.0 + 1.5 * HL)
        assert final.strength == pytest.approx(0.5 * boosted.strength, rel=1e-12)

    def test_access_restarts_decay_interval(self):
        e = _entry().access(current_time=T0 + 900.0)
        assert e.last_decayed == T0 + 900.0
        assert e.forget(T0 + 900.0 + HL).strength == pytest.approx(
            0.5 * e.strength, rel=1e-12
        )

    def test_promote_preserves_the_anchor(self):
        e = _entry().forget(T0 + 600.0)
        from isonome.mneme.hierarchical import MemoryTier

        p = e.promote(MemoryTier.EPISODIC)
        assert p.last_decayed == e.last_decayed


# ── 5-6: the maintenance loop ───────────────────────────────────────


class TestConsolidateLoop:
    def test_consolidate_accepts_an_injected_clock(self):
        m = HierarchicalMneme()
        e = m.store("clock probe", significance=0.1)
        m.consolidate(now=e.last_rehearsed + HL)
        assert m._working[e.id].strength == pytest.approx(0.5, rel=1e-9)

    def test_per_tick_consolidation_equals_one_shot(self):
        """The defect in one assertion: 60 ticks must not be 60 half-lives."""
        m = HierarchicalMneme()
        e = m.store("tick probe", significance=0.1)
        t0 = e.last_rehearsed
        for i in range(1, 61):
            m.consolidate(now=t0 + i * 60.0)
        expected = math.exp(-3600.0 * math.log(2) / HL)
        assert m._working[e.id].strength == pytest.approx(expected, rel=1e-9)

    def test_sixty_ticks_do_not_prune_what_one_half_life_keeps(self):
        m = HierarchicalMneme()
        e = m.store("survivor", significance=0.1)
        t0 = e.last_rehearsed
        for i in range(1, 61):
            m.consolidate(now=t0 + i * 60.0)
        assert e.id in m._working  # 0.5 > FORGET_THRESHOLD (0.05)
        assert not m._working[e.id].is_forgotten()

    def test_pillar_tick_loop_matches_wall_clock(self, monkeypatch):
        """MnemePillar._on_equilibrium_sync calls consolidate() per tick."""
        now = {"t": T0}

        def fake_time():
            return now["t"]

        monkeypatch.setattr(
            "isonome.mneme.hierarchical.time.time", fake_time
        )

        engine = EquilibriumEngine()
        state = AgentState(identity=AgentIdentity(name="tick"), tensions=engine.snapshot())
        pillar = MnemePillar(name="memory")
        pillar.initialize(state)
        pillar.mneme._consolidation_sig = 10.0  # keep the probe in working memory
        entry = pillar.mneme.store("pillar probe", significance=0.0)
        t0 = entry.last_rehearsed

        view = engine.view_for(pillar.pillar)
        for i in range(1, 61):
            now["t"] = t0 + i * 60.0
            pillar._on_equilibrium_sync(view)

        expected = math.exp(-3600.0 * math.log(2) / HL)
        got = pillar.mneme._working[entry.id].strength
        assert got == pytest.approx(expected, rel=1e-6)

        # 141 ticks at 1 s ticks used to land at 0.9602 instead of 0.9994
        now["t"] = t0 + 3600.0
        for _ in range(141):
            now["t"] += 1.0
            pillar._on_equilibrium_sync(view)
        expected_141 = math.exp(-(3600.0 + 141.0) * math.log(2) / HL)
        assert pillar.mneme._working[entry.id].strength == pytest.approx(
            expected_141, rel=1e-4
        )


# ── 7: persistence ─────────────────────────────────────────────────


class TestSerialization:
    def test_roundtrip_preserves_last_decayed(self):
        m = HierarchicalMneme()
        e = m.store("persist me", significance=0.1)
        m.consolidate(now=e.last_rehearsed + 600.0)
        stamped = m._working[e.id].last_decayed
        assert stamped is not None

        restored = HierarchicalMneme.from_dict(m.to_dict())
        assert restored._working[e.id].last_decayed == pytest.approx(stamped)
        # Re-loading must not re-charge the already-elapsed interval.
        assert restored._working[e.id].strength == pytest.approx(
            m._working[e.id].strength, rel=1e-12
        )

    def test_legacy_payload_falls_back_to_last_rehearsed(self):
        m = HierarchicalMneme()
        e = m.store("legacy entry", significance=0.1)
        data = m.to_dict()
        for key in ("working", "episodic", "semantic"):
            for item in data.get(key, []):
                item.pop("last_decayed", None)

        restored = HierarchicalMneme.from_dict(data)
        got = restored._working[e.id]
        assert got.last_decayed == got.last_rehearsed
        assert got.decay_anchor() == got.last_rehearsed
