"""Tests for iteration-049: the injected clock reaches every Mneme mutator.

DEP-023 (knowledge-bank DISCOVERY 2027-01-01): ``consolidate(now=...)`` was
driveable but ``recall()`` was not — ``entry.access()`` fell through to
``time.time()`` and stamped the wall clock into ``last_decayed``. On an
injected clock the accessed entry then charged zero elapsed time on the next
consolidation while every peer was charged the full interval (+0.048 of
manufactured "retrieval protection" at 1 h, exact signature of reconsolidation).

The audit that DEP-023 asked for (PITFALL: a fake clock only works if every
entry point that stamps time honours it) found the same class of defect on
the rehearsal paths: ``rehearse()`` and ``rehearse_by_tags()`` had no clock,
and ``rehearse_due_candidates(current_time=...)`` accepted one and dropped it
before calling ``rehearse()``.

Pinned here:
  1. ``recall(now=t)`` stamps ``t`` (never wall time) into ``last_accessed``
     and ``last_decayed`` of every returned entry, and into the stored copy;
  2. the default (``now=None``) still stamps wall time — production
     behaviour is unchanged;
  3. the documented +0.03 access boost is untouched and is clipped at 1.0;
  4. N recalls at one timestamp anchor exactly where one recall at that
     timestamp does (no compounding);
  5. a recalled entry decays alongside its peers — the gap to a peer after
     an interval is the boost carried through the same decay, nothing more;
  6. an injected clock is the caller's contract to keep monotone — there is
     no anchor clamp, because ``store()`` has no clock yet (DEP-024), so a
     fresh entry's anchor is wall time and a clamp would pin it there;
  7. ``rehearse(now=...)`` / ``rehearse_by_tags(now=...)`` /
     ``rehearse_due_candidates(current_time=...)`` stamp the injected clock
     on every branch, and default to wall time.
"""

from __future__ import annotations

import time

import pytest

from isonome.mneme.hierarchical import HierarchicalMneme, MemoryEntry

HL = 3600.0
T0 = 1000.0
H = 3600.0
ACCESS_BOOST = 0.03
WALL = 1e9  # a wall-clock epoch stamp is ~1.7e9; an injected clock here is ~1e3


def _mneme(now: float = T0) -> HierarchicalMneme:
    """Four entries promoted to episodic memory, all anchored at ``now``."""
    m = HierarchicalMneme()
    for content in ("fruit item0", "fruit item1", "tool item0", "animal item0"):
        m.store(content, significance=0.8, tags=(content.split()[0],))
        m.consolidate(now=now)
    return m


def _by_content(m: HierarchicalMneme) -> dict[str, MemoryEntry]:
    return {e.content: e for e in m.episodic_memory}


def _decay_factor(m: HierarchicalMneme, t_before: float, t_after: float) -> float:
    """What one consolidation over (t_before, t_after) does to an untouched entry.

    Measured from a peer rather than recomputed, so the test states the
    relation ("the accessed entry decays like its peers") and not the formula.
    """
    before = _by_content(m)["animal item0"].strength
    m.consolidate(now=t_after)
    after = _by_content(m)["animal item0"].strength
    return after / before


# ── 1-3: recall() stamps the injected clock ──────────────────────────


class TestRecallHonoursTheClock:
    def test_recall_stamps_now_into_returned_and_stored_entry(self):
        m = _mneme()
        t = T0 + 3 * H
        m.consolidate(now=t)
        got = m.recall("fruit item0", max_results=1, now=t)
        assert len(got) == 1
        assert got[0].last_accessed == t
        assert got[0].last_decayed == t
        stored = _by_content(m)["fruit item0"]
        assert stored.last_accessed == t
        assert stored.last_decayed == t
        assert stored.access_count == got[0].access_count

    def test_recall_does_not_leak_wall_clock(self):
        m = _mneme()
        t = T0 + 3 * H
        m.consolidate(now=t)
        got = m.recall("fruit item0", max_results=1, now=t)
        assert got[0].last_decayed < WALL
        assert got[0].last_accessed < WALL

    def test_default_recall_still_stamps_wall_clock(self):
        """Production behaviour: now=None -> time.time(), as before."""
        m = _mneme()
        wall = time.time()
        before = _by_content(m)["fruit item0"].last_decayed
        assert before is not None and before < WALL  # injected-clock fixture
        got = m.recall("fruit item0", max_results=1)
        assert got[0].last_decayed > WALL
        assert abs(got[0].last_decayed - wall) < 60.0
        assert abs(got[0].last_accessed - wall) < 60.0

    def test_access_boost_is_unchanged_and_clipped(self):
        m = _mneme()
        t = T0 + 3 * H
        m.consolidate(now=t)
        before = _by_content(m)["fruit item0"].strength
        got = m.recall("fruit item0", max_results=1, now=t)
        assert got[0].strength == min(1.0, before + ACCESS_BOOST)
        assert got[0].strength == pytest.approx(before + ACCESS_BOOST, rel=1e-12)

    def test_boost_clips_at_the_ceiling(self):
        m = _mneme()  # strength 1.0
        got = m.recall("fruit item0", max_results=1, now=T0)
        assert got[0].strength == 1.0
        assert got[0].last_decayed == T0

    def test_multiple_recalls_at_one_clock_anchor_where_one_does(self):
        m_many = _mneme()
        m_one = _mneme()
        t = T0 + 3 * H
        m_many.consolidate(now=t)
        m_one.consolidate(now=t)
        for _ in range(5):
            m_many.recall("fruit item0", max_results=1, now=t)
        m_one.recall("fruit item0", max_results=1, now=t)
        assert (
            _by_content(m_many)["fruit item0"].last_decayed
            == _by_content(m_one)["fruit item0"].last_decayed
            == t
        )

    def test_recall_then_consolidate_at_same_clock_charges_nothing(self):
        m = _mneme()
        t = T0 + 3 * H
        m.consolidate(now=t)
        got = m.recall("fruit item0", max_results=1, now=t)
        strength_at_recall = got[0].strength
        m.consolidate(now=t)
        assert _by_content(m)["fruit item0"].strength == strength_at_recall


# ── 4-5: decay symmetry (the DEP-023 exit question) ──────────────────


class TestRecalledEntryDecaysWithItsPeers:
    def test_decay_ratio_is_shared_after_a_recall(self):
        m = _mneme()
        t = T0 + 3 * H
        m.consolidate(now=t)
        before = _by_content(m)
        accessed_before = before["fruit item0"].strength
        peer_before = before["fruit item1"].strength

        m.recall("fruit item0", max_results=1, now=t)
        m.consolidate(now=t + H)
        after = _by_content(m)

        peer_decay = after["fruit item1"].strength / peer_before
        accessed_decay = after["fruit item0"].strength / (
            accessed_before + ACCESS_BOOST
        )
        assert accessed_decay == pytest.approx(peer_decay, rel=1e-12)

    def test_gap_to_peer_is_exactly_the_boost_carried_through_decay(self):
        """Pre-fix this gap was +0.048 (boost undecayed + the peer's full decay)."""
        m = _mneme()
        t = T0 + 3 * H
        m.consolidate(now=t)
        before = _by_content(m)
        m.recall("fruit item0", max_results=1, now=t)
        m.consolidate(now=t + H)
        after = _by_content(m)

        decay = after["fruit item1"].strength / before["fruit item1"].strength
        expected = ACCESS_BOOST * decay
        gap = after["fruit item0"].strength - after["fruit item1"].strength
        assert gap == pytest.approx(expected, rel=1e-12)
        assert gap - expected == pytest.approx(0.0, abs=1e-15)

    def test_wall_clock_recall_is_the_only_thing_that_breaks_symmetry(self):
        """The confound still exists when the caller lies about the clock.

        A probe that mixes clocks (recall() default on an injected-clock store)
        reproduces the old artifact — which is why the audit has to be
        explicit, not automatic.
        """
        m = _mneme()
        t = T0 + 3 * H
        m.consolidate(now=t)
        m.recall("fruit item0", max_results=1)  # wall clock, on an injected store
        m.consolidate(now=t + H)
        after = _by_content(m)
        peer_before = _decay_factor(_mneme(), t, t + H)
        assert after["fruit item1"].strength == pytest.approx(peer_before, rel=1e-12)
        # accessed entry was stamped in the far future -> charged no decay
        assert after["fruit item0"].strength > after["fruit item1"].strength + 0.04


# ── 6: the clock contract (documented limitation, DEP-024) ───────────


class TestClockContract:
    """An injected clock must be monotone: access()/rehearse() stamp t as given.

    There is no anchor clamp because there cannot be one yet: ``store()`` has
    no clock (DEP-024), so a freshly created entry's anchor is wall time and
    clamping ``max(t, anchor)`` would pin a promoted entry to the wall clock
    forever — the regression that motivated registering DEP-024 instead.
    """

    def test_access_before_the_anchor_moves_the_anchor_backwards(self):
        m = _mneme()
        t = T0 + 3 * H
        m.consolidate(now=t)
        got = m.recall("fruit item0", max_results=1, now=T0)  # earlier than anchor
        assert got[0].last_decayed == T0  # documented: no clamp, monotone clock
        assert got[0].last_accessed == T0

    def test_default_wall_clock_entry_is_created_at_wall_time(self):
        """DEP-024: store() has no clock, so a fresh entry is born on the wall."""
        m = HierarchicalMneme()
        entry = m.store("fruit fresh", significance=0.8)
        assert entry.created_at > WALL
        assert entry.last_rehearsed > WALL
        assert entry.last_decayed is None


# ── 7: rehearsal paths thread the clock ──────────────────────────────


class TestRehearsalPathsThreadTheClock:
    def test_rehearse_now_stamps_last_rehearsed_and_anchor(self):
        m = _mneme()
        t = T0 + 3 * H
        m.consolidate(now=t)
        entry = _by_content(m)["fruit item0"]
        got = m.rehearse(entry.id, now=t)
        assert got is not None
        assert got.last_rehearsed == t
        assert got.last_decayed == t
        assert got.strength == pytest.approx(min(1.0, entry.strength + 0.15), rel=1e-12)
        assert _by_content(m)["fruit item0"].last_rehearsed == t

    def test_rehearse_default_stamps_wall_clock(self):
        m = _mneme()
        wall = time.time()
        entry = _by_content(m)["fruit item0"]
        got = m.rehearse(entry.id)
        assert got is not None
        assert got.last_rehearsed > WALL
        assert abs(got.last_rehearsed - wall) < 60.0

    def test_rehearse_by_tags_now_stamps_every_matching_entry(self):
        m = _mneme()
        t = T0 + 3 * H
        m.consolidate(now=t)
        count = m.rehearse_by_tags(frozenset({"fruit"}), now=t)
        assert count == 2
        for content in ("fruit item0", "fruit item1"):
            e = _by_content(m)[content]
            assert e.last_rehearsed == t
            assert e.last_decayed == t
        untouched = _by_content(m)["tool item0"]
        assert untouched.last_rehearsed == T0
        assert untouched.last_decayed == t

    @pytest.mark.parametrize(
        "ece,over,under,predictions",
        [
            (0.20, True, False, 20),  # overconfident branch
            (0.20, False, True, 20),  # underconfident branch
            (0.03, False, False, 20),  # well-calibrated branch (significance-gated)
            (0.10, False, False, 20),  # default branch
        ],
    )
    def test_rehearse_by_tags_threads_the_clock_on_every_calibration_branch(
        self, ece, over, under, predictions
    ):
        m = _mneme()
        t = T0 + 3 * H
        m.consolidate(now=t)
        m.set_calibration_state(
            ece=ece,
            bias=0.0,
            is_overconfident=over,
            is_underconfident=under,
            total_predictions=predictions,
        )
        assert m.rehearse_by_tags(frozenset({"fruit"}), now=t) >= 1
        for content in ("fruit item0", "fruit item1"):
            assert _by_content(m)[content].last_rehearsed == t
            assert _by_content(m)[content].last_decayed == t

    def test_rehearse_due_candidates_forwards_the_injected_clock(self):
        """current_time was accepted and dropped before the fix."""
        m = _mneme()
        t = T0 + 30 * 24 * H  # long past every rehearsal interval
        count = m.rehearse_due_candidates(current_time=t)
        assert count >= 1
        rehearsed = [e for e in m.episodic_memory if e.last_rehearsed == t]
        assert len(rehearsed) == count
        assert all(e.last_decayed == t for e in rehearsed)
        assert all(e.last_decayed < WALL for e in rehearsed)

    def test_rehearse_due_candidates_default_still_uses_wall_clock(self):
        m = _mneme()
        wall = time.time()
        count = m.rehearse_due_candidates()
        assert count >= 1
        rehearsed = [e for e in m.episodic_memory if e.last_rehearsed > WALL]
        assert len(rehearsed) == count
        assert all(abs(e.last_rehearsed - wall) < 60.0 for e in rehearsed)


# ── the retrieval-practice paradigm itself is unchanged ──────────────


class TestRetrievalPracticeSignatureUnchanged:
    """DEP-022 stands: the clock fix changes no strength policy.

    On a driven clock, practice x6 lifts Rp+ and leaves Rp- and Nrp
    bit-identical — the same finding as before the fix, now measured without
    the clock confound.
    """

    def test_rp_minus_and_baseline_are_bit_identical_after_practice(self):
        m = _mneme()
        t = T0 + 3 * H
        m.consolidate(now=t)
        before = {e.content: e.strength for e in m.episodic_memory}
        for _ in range(6):
            m.recall("fruit item0", max_results=1, now=t)
        after = {e.content: e.strength for e in m.episodic_memory}
        assert after["fruit item0"] - before["fruit item0"] == pytest.approx(
            0.056126, abs=1e-6
        )
        assert after["fruit item1"] == before["fruit item1"]
        assert after["animal item0"] == before["animal item0"]

    def test_practice_does_not_protect_against_decay(self):
        m = _mneme()
        t = T0 + 3 * H
        m.consolidate(now=t)
        before = _by_content(m)
        for _ in range(6):
            m.recall("fruit item0", max_results=1, now=t)
        m.consolidate(now=t + H)
        after = _by_content(m)
        peer_decay = after["fruit item1"].strength / before["fruit item1"].strength
        assert after["fruit item0"].strength == pytest.approx(
            1.0 * peer_decay, rel=1e-12
        )
