"""Tests for iteration-050: the encoding path takes a clock (DEP-024).

DEP-023 threaded a clock through every *mutator* (``consolidate``, ``recall``,
``rehearse``, ``rehearse_by_tags``, ``rehearse_due_candidates``).  The encoder
was left out: ``store()`` stamped ``created_at`` / ``last_accessed`` /
``last_rehearsed`` with ``time.time()``, so a fresh entry was *born on the
wall* (~1.7e9) even when the caller drove an injected clock.  Two consequences
were measured and recorded as DEP-024:

  * a fake-clock experiment could not express an entry's lifetime — it had to
    back-date entries with a private rewrite of ``_episodic`` (the probe's
    ``_rewind``, copied into the dashboard self-test and into every new
    experiment);
  * the obvious anchor clamp ``last_decayed = max(t, anchor)`` was written and
    reverted, because a wall-born entry's anchor is ~1.7e9 and ``max(t0,
    anchor)`` pinned the promoted entry to the wall (every strength 1.0).

Pinned here:
  1. ``store(now=t0)`` stamps ``created_at`` / ``last_accessed`` /
     ``last_rehearsed`` with ``t0`` and leaves ``last_decayed`` unset (so the
     decay anchor is ``t0``, not the wall);
  2. the default (``now=None``) still stamps wall time — production behaviour
     is bit-identical;
  3. ``store_batch(now=)`` and ``import_from_attention(now=)`` forward the
     clock;
  4. an experiment can be driven end-to-end on an injected clock through the
     public API only, with no private collection writes and no wall stamp;
  5. the promotion path carries the injected epoch into episodic memory;
  6. two runs of the same driven timeline are bit-reproducible;
  7. there is still no anchor clamp — the contract "an injected clock must be
     monotone" is unchanged, because a wall-born entry (the production
     default) would be pinned by one.
"""

from __future__ import annotations

import math
import time

import pytest

from isonome.mneme.hierarchical import HierarchicalMneme, MemoryEntry, MemoryTier

T0 = 1000.0
H = 3600.0
WALL = 1e9  # wall epoch ~1.7e9; an injected clock here is ~1e3
EPISODIC_HL = 86400.0


def _stamps(entry: MemoryEntry) -> tuple[float, float, float]:
    return entry.created_at, entry.last_accessed, entry.last_rehearsed


# ── 1-2: store() honours an injected clock; default unchanged ────────


class TestStoreHonoursTheClock:
    def test_store_stamps_now_into_the_three_anchors(self):
        m = HierarchicalMneme()
        entry = m.store("fruit item0", significance=0.8, tags=("fruit",), now=T0)
        assert entry.created_at == T0
        assert entry.last_accessed == T0
        assert entry.last_rehearsed == T0
        assert entry.last_decayed is None
        assert entry.decay_anchor() == T0
        stored = m._working[entry.id]
        assert _stamps(stored) == (T0, T0, T0)

    def test_store_does_not_leak_wall_clock(self):
        m = HierarchicalMneme()
        entry = m.store("fruit item0", now=T0)
        assert max(_stamps(entry)) < WALL
        assert entry.decay_anchor() < WALL

    def test_default_store_still_stamps_wall_clock(self):
        """Production behaviour: now=None -> time.time(), as before."""
        m = HierarchicalMneme()
        wall = time.time()
        entry = m.store("fruit fresh", significance=0.8)
        assert entry.created_at > WALL
        assert entry.last_rehearsed > WALL
        assert entry.last_accessed > WALL
        assert abs(entry.created_at - wall) < 60.0
        assert entry.last_decayed is None

    def test_store_accepts_now_only_as_a_keyword(self):
        m = HierarchicalMneme()
        with pytest.raises(TypeError):
            m.store("fruit item0", 0.8, None, (), None, T0)  # type: ignore[misc]

    def test_store_entries_are_still_distinct_objects(self):
        """now= is a timestamp, not an identity: two stores are two entries."""
        m = HierarchicalMneme()
        a = m.store("same", now=T0)
        b = m.store("same", now=T0)
        assert a.id != b.id
        assert len(m.working_memory) == 2


# ── 3: batch + attention import forward the clock ────────────────────


class TestEncodingPathsForwardTheClock:
    def test_store_batch_stamps_every_entry(self):
        m = HierarchicalMneme()
        entries = m.store_batch([("fruit item0", 0.8), ("tool item0", 0.8)], now=T0)
        assert len(entries) == 2
        assert all(_stamps(e) == (T0, T0, T0) for e in entries)
        assert all(e.decay_anchor() == T0 for e in entries)

    def test_store_batch_default_is_wall(self):
        m = HierarchicalMneme()
        wall = time.time()
        entries = m.store_batch([("fruit item0", 0.8)])
        assert entries[0].created_at > WALL
        assert abs(entries[0].created_at - wall) < 60.0

    def test_import_from_attention_forwards_the_clock(self):
        m = HierarchicalMneme()
        entry = m.import_from_attention("chunk", 0.9, tags=("attn",), now=T0)
        assert entry is not None
        assert _stamps(entry) == (T0, T0, T0)
        assert entry.decay_anchor() == T0
        assert entry.tier is MemoryTier.WORKING

    def test_import_from_attention_reject_path_is_unchanged(self):
        m = HierarchicalMneme()
        assert m.import_from_attention("noise", 0.0, now=T0) is None
        assert len(m.working_memory) == 0


# ── 4-5: a driven experiment needs nothing private ───────────────────


class TestDrivenExperimentNeedsNoPrivateAccess:
    def test_full_timeline_on_injected_clock_has_no_wall_stamp(self):
        """Study → consolidate → recall → consolidate, all on one clock."""
        m = HierarchicalMneme()
        for content in ("fruit item0", "fruit item1", "animal item0"):
            m.store(content, significance=0.8, tags=(content.split()[0],), now=T0)
            m.consolidate(now=T0)
        m.consolidate(now=T0 + 3 * H)
        m.recall("fruit item0", max_results=1, now=T0 + 3 * H)
        m.consolidate(now=T0 + 4 * H)

        for tier in (m._working, m._episodic, m._semantic):
            for e in tier.values():
                assert max(_stamps(e)) < WALL
                assert e.decay_anchor() < WALL
                assert e.last_decayed is not None and e.last_decayed < WALL

    def test_promotion_keeps_the_injected_epoch(self):
        m = HierarchicalMneme()
        m.store("fruit item0", significance=0.8, tags=("fruit",), now=T0)
        m.consolidate(now=T0)
        ep = {e.content: e for e in m.episodic_memory}
        assert "fruit item0" in ep
        assert ep["fruit item0"].created_at == T0
        assert ep["fruit item0"].last_decayed == T0
        assert ep["fruit item0"].decay_anchor() == T0

    def test_decay_is_measured_from_the_injected_birth(self):
        """3 h of injected time, nothing else: the spacing law, not the wall.

        Promotion is ``promote(...).rehearse(boost, current_time)`` — one
        rehearsal, so the episodic half-life is 86400 s × 1.5 and the 3 h
        decay factor is 2^(-1/12) = 0.943874.
        """
        m = HierarchicalMneme()
        m.store("fruit item0", significance=0.8, tags=("fruit",), now=T0)
        m.consolidate(now=T0)  # promoted to episodic; no time elapsed
        ep = {e.content: e for e in m.episodic_memory}["fruit item0"]
        assert ep.strength == 1.0
        assert ep.rehearsal_count == 1
        m.consolidate(now=T0 + 3 * H)
        ep = {e.content: e for e in m.episodic_memory}["fruit item0"]
        effective_hl = EPISODIC_HL * (1.5**ep.rehearsal_count)
        expected = math.exp(-(3 * H) * math.log(2) / effective_hl)
        assert ep.strength == pytest.approx(expected, rel=1e-12)
        assert ep.strength == pytest.approx(
            2 ** (-(3 * H) / (EPISODIC_HL * 1.5)), rel=1e-12
        )

    def test_an_experiment_is_bit_reproducible_across_runs(self):
        def run() -> dict[str, float]:
            m = HierarchicalMneme()
            for content in ("fruit item0", "fruit item1", "tool item0", "animal item0"):
                m.store(content, significance=0.8, tags=(content.split()[0],), now=T0)
                m.consolidate(now=T0)
            m.consolidate(now=T0 + 3 * H)
            for _ in range(6):
                m.recall("fruit item0", max_results=1, now=T0 + 3 * H)
            m.consolidate(now=T0 + 4 * H)
            return {
                e.content: e.strength
                for tier in (m.working_memory, m.episodic_memory, m.semantic_memory)
                for e in tier
            }

        first, second = run(), run()
        assert first == second  # exact float equality, not approx


# ── 6-7: the contract is unchanged — no anchor clamp ─────────────────


class TestNoAnchorClamp:
    """``store()`` now has a clock, but the clamp is still not shipped.

    A clamp on ``access()``/``rehearse()`` would guard an out-of-order
    clock, but the production default still births entries on the wall
    (~1.7e9): clamping ``max(t, anchor)`` would pin a wall-born entry into a
    fake-clock experiment forever.  The safe unit is "an entry born on the
    injected clock", which is now expressible — the contract stays
    "the caller's clock must be monotone".
    """

    def test_backwards_access_still_moves_the_anchor(self):
        m = HierarchicalMneme()
        m.store("fruit item0", now=T0)
        m.consolidate(now=T0 + 3 * H)
        got = m.recall("fruit item0", max_results=1, now=T0)
        assert got[0].last_decayed == T0
        assert got[0].last_accessed == T0

    def test_a_clamp_would_pin_a_wall_born_entry(self):
        """The reason the clamp stays out: store()'s default is still the wall.

        A wall-born entry accessed on an injected clock would be clamped to
        ``max(t0, created_at)`` = ~1.7e9, charged zero elapsed time forever.
        The code stamps ``t0`` instead, so the anchor moves off the wall.
        """
        m = HierarchicalMneme()
        entry = m.store("fruit fresh", significance=0.8)  # born on the wall
        assert entry.created_at > WALL
        got = m.recall("fruit fresh", max_results=1, now=T0)
        assert max(T0, entry.decay_anchor()) > WALL  # what the clamp would write
        assert got[0].last_decayed == T0  # what the code writes

    def test_injected_birth_cannot_be_pinned_by_max(self):
        """With store(now=t0) the rejected clamp would be a no-op here."""
        m = HierarchicalMneme()
        m.store("fruit item0", now=T0)
        m.consolidate(now=T0 + 3 * H)
        ep = {e.content: e for e in m.episodic_memory}["fruit item0"]
        t = T0 + 4 * H
        assert max(t, ep.decay_anchor()) == t  # clamp would read the clock
        got = m.recall("fruit item0", max_results=1, now=t)
        assert got[0].last_decayed == t
