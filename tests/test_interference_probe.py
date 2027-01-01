"""Tests pinning ``examples/interference_probe.py`` as a clock-driven study.

Research direction 7 / DEP-022 established the finding (no interference term in
Mneme).  DEP-024 was the harness debt that came with it: the study had to
back-date entries with a private rewrite of ``_episodic`` (``_rewind``) because
``store()`` stamped the wall clock.  These tests pin the *harness* property:

  1. the study is placed on an injected clock through the public API only —
     no private ``_rewind``, no writes to ``_episodic``;
  2. the measured values are unchanged by the switch (the finding does not
     depend on the clock hack);
  3. two runs of the same driven timeline are bit-reproducible.
"""

from __future__ import annotations

import inspect

from examples import interference_probe as probe

# ── 1: public API only ───────────────────────────────────────────────────


def test_probe_no_longer_carries_a_private_rewind() -> None:
    src = inspect.getsource(probe)
    assert not hasattr(probe, "_rewind")
    assert "def _rewind" not in src
    assert "dataclasses" not in src
    assert "._episodic" not in src  # no private collection writes


def test_study_is_stamped_on_the_injected_clock() -> None:
    m = probe._study(items=2)
    for tier in (m._working, m._episodic, m._semantic):
        for entry in tier.values():
            assert entry.created_at == probe.T0
            assert entry.last_rehearsed < 1e9
            if entry.last_decayed is not None:
                assert entry.last_decayed < 1e9


# ── 2: the finding is unchanged ──────────────────────────────────────────


def test_facilitation_only_is_unchanged() -> None:
    a = probe._cell_a(items=3, repeats=6)
    assert a["strength_before"] == 0.943874
    assert a["rp_plus_delta"] == [0.056126, 0.056126]
    assert a["rp_minus_bit_identical"] is True
    assert a["baseline_bit_identical"] is True


def test_rif_signature_is_still_zero_at_every_delay() -> None:
    b = probe._cell_b(items=3, repeats=6, delays=(0.0, probe.HOUR, 24 * probe.HOUR))
    assert b["rif_all_zero"] is True
    assert [row["rif"] for row in b["rows"]] == [0.0, 0.0, 0.0]


def test_blocking_is_still_by_rank_not_strength() -> None:
    c = probe._cell_c(items=12, repeats=6)
    assert c["practised_rank_before"] == 11
    assert c["practised_rank_after"] == 0
    assert c["rival_strength_unchanged"] is True
    assert c["rival_strength_before"] == 0.943874


def test_clock_confound_is_gone_on_the_driven_study() -> None:
    e = probe._cell_e()
    assert e["clock_honoured"] is True
    assert e["default_recall_stamps_wall_clock"] is True  # default unchanged
    assert e["spurious_protection"] == 0.0


def test_practice_on_the_driven_clock_shows_no_protection() -> None:
    g = probe._cell_g()
    assert g["rp_minus_bit_identical"] is True
    assert g["baseline_bit_identical"] is True
    assert g["spurious_protection"] == 0.0


# ── 3: bit-reproducible ──────────────────────────────────────────────────


def test_two_runs_of_the_driven_study_match_exactly() -> None:
    assert probe._cell_a(items=3, repeats=6) == probe._cell_a(items=3, repeats=6)
    assert probe._cell_c() == probe._cell_c()
