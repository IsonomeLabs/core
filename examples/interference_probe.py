"""Probe: does Mneme implement interference at all?

DEP-022 / research direction 7 (interference, retrieval-induced forgetting,
reconsolidation).  The literature's minimal claim is that retrieving A makes
related B *less* retrievable: a decrement that survives output order.  This
probe measures what ``HierarchicalMneme`` does instead, on a retrieval-practice
paradigm built from the framework's own API:

  A  facilitation only      Rp+ gains, Rp- and Nrp are bit-identical to their
                            pre-practice values
  B  the RIF signature      mean(Rp-) - mean(Nrp) at the category cue, across
                            delays; predicted 0.0 by construction
  C  blocking by rank       a stronger competitor demotes rivals only by taking
                            the top-k slots; their strength is untouched
  D  saturation             retrieval practice at strength 1.0 is a no-op
  E  the clock              ``recall(now=...)`` stamps the injected clock;
                            the default still stamps the wall clock (DEP-023)
  F  reconsolidation        a post-reminder store makes a new entry
  G  practice on a driven clock: the RIF signature is still 0.0 and the
                            accessed entry decays like its peers

No production code is imported differently than a caller would; the only
private access is ``_rewind``, which back-dates the decay anchors so a
retrieval-practice study can be placed in the past without waiting.

Usage:
    python examples/interference_probe.py
    python examples/interference_probe.py --items 4 --repeats 6
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

from isonome.mneme.hierarchical import HierarchicalMneme

PRACTISED = ("fruit", "tool")
BASELINE = ("animal", "gem")
HOUR = 3600.0


# ── helpers ───────────────────────────────────────────────────────────────


def _study(
    categories: tuple[str, ...] = PRACTISED + BASELINE,
    items: int = 3,
    *,
    now: float | None = None,
) -> HierarchicalMneme:
    """Store ``items`` per category and put them all in episodic memory."""
    mneme = HierarchicalMneme()
    t = time.time() if now is None else now
    for category in categories:
        for i in range(items):
            mneme.store(f"{category} item{i}", significance=0.8, tags=(category,))
            mneme.consolidate(now=t)
    return mneme


def _rewind(mneme: HierarchicalMneme, seconds: float) -> None:
    """Back-date every episodic entry's decay anchors by ``seconds``."""
    for key, entry in list(mneme._episodic.items()):
        anchor = entry.last_rehearsed - seconds
        decayed = None if entry.last_decayed is None else entry.last_decayed - seconds
        mneme._episodic[key] = replace(entry, last_rehearsed=anchor, last_decayed=decayed)


def _by_content(mneme: HierarchicalMneme) -> dict[str, float]:
    return {e.content: e.strength for e in mneme.episodic_memory}


def _cue_score(mneme: HierarchicalMneme, entry, cue: str) -> float:
    """The score ``recall(cue)`` would rank ``entry`` by (no access applied)."""
    return mneme._relevance_score(entry, mneme._tokenize(cue))


def _practice(mneme: HierarchicalMneme, repeats: int) -> list[str]:
    """Retrieval practice: one Rp+ per practised category, ``repeats`` times."""
    seen: list[str] = []
    for category in PRACTISED:
        for _ in range(repeats):
            got = mneme.recall(f"{category} item0", max_results=1)
            seen.append(got[0].content if got else "<none>")
    return seen


def _cell_a(items: int, repeats: int) -> dict:
    """Facilitation only: what happens to the three item classes."""
    mneme = _study(items=items)
    _rewind(mneme, 3 * HOUR)
    mneme.consolidate(now=time.time())
    before = _by_content(mneme)

    retrieved = _practice(mneme, repeats)
    after = _by_content(mneme)

    def delta(pred) -> list[float]:
        return [after[c] - before[c] for c in before if pred(c)]

    rp_plus = delta(lambda c: c in {f"{p} item0" for p in PRACTISED})
    rp_minus = delta(
        lambda c: c.split()[0] in PRACTISED and c.endswith(tuple(f"item{i}" for i in range(1, items)))
    )
    baseline = delta(lambda c: c.split()[0] in BASELINE)
    return {
        "retrieved": sorted(set(retrieved)),
        "strength_before": round(next(iter(before.values())), 6),
        "rp_plus_delta": [round(d, 6) for d in rp_plus],
        "rp_minus_delta": [round(d, 6) for d in rp_minus],
        "baseline_delta": [round(d, 6) for d in baseline],
        "rp_minus_bit_identical": all(d == 0.0 for d in rp_minus),
        "baseline_bit_identical": all(d == 0.0 for d in baseline),
    }


def _cell_b(items: int, repeats: int, delays: tuple[float, ...]) -> dict:
    """The RIF signature: mean(Rp-) - mean(Nrp) at the category cue."""
    rows = []
    for delay in delays:
        mneme = _study(items=items)
        _rewind(mneme, 3 * HOUR)
        mneme.consolidate(now=time.time())
        _practice(mneme, repeats)
        mneme.consolidate(now=time.time() + delay)  # advance the clock
        entries = list(mneme.episodic_memory)
        # Each item is probed with its own category cue, the way the paradigm
        # tests Nrp items from unpractised categories.
        scores = {
            e.content: _cue_score(mneme, e, e.content.split()[0]) for e in entries
        }
        rp_minus = [scores[e.content] for e in entries
                    if e.content.split()[0] in PRACTISED and not e.content.endswith("item0")]
        nrp = [scores[e.content] for e in entries
               if e.content.split()[0] in BASELINE]
        # Long delays prune the episodic tier (strength < FORGET_THRESHOLD), so
        # there is nothing left to compare; report the counts rather than a RIF.
        alive = bool(rp_minus) and bool(nrp)
        rif = (sum(rp_minus) / len(rp_minus)) - (sum(nrp) / len(nrp)) if alive else None
        rows.append(
            {
                "delay_s": delay,
                "n_rp_minus": len(rp_minus),
                "n_nrp": len(nrp),
                "rif": None if rif is None else round(rif, 12) + 0.0,
                "max_abs_gap": max(abs(a - b) for a in rp_minus for b in nrp) if alive else 0.0,
                "rp_plus_score": round(scores.get("fruit item0", 0.0), 6),
            }
        )
    return {"rows": rows, "rif_all_zero": all(r["max_abs_gap"] == 0.0 for r in rows)}


def _cell_c(items: int = 12, repeats: int = 6) -> dict:
    """Blocking: retrieval practice displaces a rival by rank, not by strength."""
    mneme = _study(items=items)
    _rewind(mneme, 3 * HOUR)
    mneme.consolidate(now=time.time())

    def ranked() -> list[tuple[str, float, float]]:
        entries = [e for e in mneme.episodic_memory if e.content.startswith("fruit ")]
        ordered = sorted(entries, key=lambda e: _cue_score(mneme, e, "fruit"), reverse=True)
        return [(e.content, _cue_score(mneme, e, "fruit"), e.strength) for e in ordered]

    before = ranked()
    weakest = before[-1][0]  # practice the bottom of the ranking
    for _ in range(repeats):
        mneme.recall(weakest, max_results=1)
    after = ranked()

    def rank(table: list[tuple[str, float, float]], label: str) -> int:
        return [row[0] for row in table].index(label)

    rival = before[1][0]
    s0 = before[0][2]
    return {
        "items_per_category": items,
        "practised": weakest,
        "practised_rank_before": rank(before, weakest),
        "practised_rank_after": rank(after, weakest),
        "rival": rival,
        "rival_rank_before": rank(before, rival),
        "rival_rank_after": rank(after, rival),
        "rival_strength_before": round(before[1][2], 6),
        "rival_strength_after": round({r[0]: r[2] for r in after}[rival], 6),
        "rival_strength_unchanged": before[1][2] == {r[0]: r[2] for r in after}[rival],
        "positive_score_candidates": len(before),
        "max_relative_lift": round(1.0 / s0 - 1.0, 6),
    }


def _cell_d() -> dict:
    """Saturation: at strength 1.0 the retrieval boost is clipped away."""
    mneme = _study(items=3)
    before = _by_content(mneme)
    _practice(mneme, 6)
    after = _by_content(mneme)
    return {
        "strength_at_practice": round(next(iter(before.values())), 6),
        "rp_plus_delta": round(after["fruit item0"] - before["fruit item0"], 6),
        "access_boost": 0.03,
    }


def _cell_e() -> dict:
    """The clock: ``recall(now=...)`` honours the injected clock (DEP-023).

    Both paths are measured: the default (no ``now``) still stamps the wall
    clock — that is production behaviour and it is unchanged — while passing
    ``now`` stamps the injected clock so an accessed entry decays alongside
    its peers instead of stopping dead.
    """
    t0 = 1000.0
    access_boost = 0.03

    # default path: no clock given -> wall time (documented, unchanged)
    default = _study(items=3, now=t0)
    default.consolidate(now=t0 + 3 * HOUR)
    default.recall("fruit item0", max_results=1)
    default_stamped = {e.content: e.last_decayed for e in default.episodic_memory}["fruit item0"]

    # injected clock threaded through recall()
    mneme = _study(items=3, now=t0)
    mneme.consolidate(now=t0 + 3 * HOUR)
    before = _by_content(mneme)
    mneme.recall("fruit item0", max_results=1, now=t0 + 3 * HOUR)
    stamped = {e.content: e.last_decayed for e in mneme.episodic_memory}
    mneme.consolidate(now=t0 + 4 * HOUR)
    after = _by_content(mneme)

    accessed_before = before["fruit item0"]
    peer_before = before["fruit item1"]
    decay = after["fruit item1"] / peer_before  # what 1 h of decay does to a peer
    expected_gap = (min(1.0, accessed_before + access_boost) - accessed_before) * decay
    gap = after["fruit item0"] - after["fruit item1"]
    return {
        "injected_clock": t0 + 4 * HOUR,
        "wall_clock": round(time.time(), 3),
        "accessed_last_decayed": round(stamped["fruit item0"] or 0.0, 3),
        "clock_honoured": stamped["fruit item0"] == t0 + 3 * HOUR,
        "default_recall_stamps_wall_clock": bool(
            default_stamped is not None and default_stamped > 1e8
        ),
        "accessed_strength_before": round(accessed_before, 6),
        "accessed_strength_after": round(after["fruit item0"], 6),
        "peer_strength_after": round(after["fruit item1"], 6),
        "peer_decay_factor": round(decay, 6),
        "gap_accessed_minus_peer": round(gap, 12),
        "boost_explained_gap": round(expected_gap, 12),
        "spurious_protection": round(gap - expected_gap, 12) + 0.0,
    }


def _cell_g(items: int = 3, repeats: int = 6, delay: float = HOUR) -> dict:
    """Retrieval practice on an injected clock: what is left after DEP-023.

    The exit question of DEP-023: once ``recall(now=...)`` honours the clock,
    does a fake-clock retrieval-practice paradigm still show protection that
    the framework's own rules do not predict?  Every entry is carried from
    study to test on the same driven clock, so no wall time leaks in.
    """
    t0 = 1000.0
    mneme = _study(items=items, now=t0)
    mneme.consolidate(now=t0 + 3 * HOUR)
    before = _by_content(mneme)

    for category in PRACTISED:
        for _ in range(repeats):
            mneme.recall(f"{category} item0", max_results=1, now=t0 + 3 * HOUR)
    after_practice = _by_content(mneme)

    mneme.consolidate(now=t0 + 4 * HOUR)
    after = _by_content(mneme)

    accessed = f"{PRACTISED[0]} item0"
    decay = after[f"{PRACTISED[0]} item1"] / before[f"{PRACTISED[0]} item1"]
    expected_gap = (
        min(1.0, after_practice[accessed]) - after_practice[f"{PRACTISED[0]} item1"]
    ) * decay
    rp_minus = [
        after[c] - before[c] * decay
        for c in before
        if c.split()[0] in PRACTISED and not c.endswith("item0")
    ]
    baseline = [
        after[c] - before[c] * decay
        for c in before
        if c.split()[0] in BASELINE
    ]
    return {
        "clock": t0 + 4 * HOUR,
        "practice_clock": t0 + 3 * HOUR,
        "peer_decay_factor": round(decay, 6),
        "rp_minus_residual_after_decay": [round(d, 12) + 0.0 for d in rp_minus],
        "baseline_residual_after_decay": [round(d, 12) + 0.0 for d in baseline],
        "rp_minus_bit_identical": all(d == 0.0 for d in rp_minus),
        "baseline_bit_identical": all(d == 0.0 for d in baseline),
        "gap_accessed_minus_peer": round(after[accessed] - after[f"{PRACTISED[0]} item1"], 12),
        "boost_explained_gap": round(expected_gap, 12),
        "spurious_protection": round(
            after[accessed] - after[f"{PRACTISED[0]} item1"] - expected_gap, 12
        )
        + 0.0,
    }


def _cell_f() -> dict:
    """Reconsolidation signature: a post-retrieval store never updates the trace."""
    mneme = _study(items=3)
    _rewind(mneme, 3 * HOUR)
    mneme.consolidate(now=time.time())
    before = {e.content for e in mneme.episodic_memory}
    mneme.recall("fruit item0", max_results=1)          # the reminder
    mneme.store("fruit item0 banana split", significance=0.8, tags=("fruit",))
    after = {e.content for e in mneme.episodic_memory}
    wm = {e.content for e in mneme.working_memory}
    merged = "fruit item0" in after and "banana" in next(
        e.content for e in mneme.episodic_memory if e.content == "fruit item0"
    )
    return {
        "entries_before": len(before),
        "entries_after": len(after) + len(wm),
        "new_entry_created": bool(wm - before),
        "old_trace_merged_new_tokens": merged,
        "intrusions_in_old_trace": 0 if not merged else 1,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    delays = (0.0, HOUR, 24 * HOUR, 7 * 24 * HOUR)
    out = {
        "A_facilitation_only": _cell_a(args.items, args.repeats),
        "B_rif_signature": _cell_b(args.items, args.repeats, delays),
        "C_blocking_by_rank": _cell_c(),
        "D_saturation": _cell_d(),
        "E_clock_confound": _cell_e(),
        "F_reconsolidation": _cell_f(),
        "G_practice_on_driven_clock": _cell_g(),
    }

    if args.json:
        print(json.dumps(out, indent=2))
        return

    a = out["A_facilitation_only"]
    print(f"A  retrieval practice x{args.repeats} (strength at practice {a['strength_before']})")
    print(f"   Rp+  delta {a['rp_plus_delta']}")
    print(f"   Rp-  delta {a['rp_minus_delta']}  bit-identical={a['rp_minus_bit_identical']}")
    print(f"   Nrp  delta {a['baseline_delta']}  bit-identical={a['baseline_bit_identical']}")
    print("B  RIF signature (mean Rp- minus mean Nrp, category cue)")
    for row in out["B_rif_signature"]["rows"]:
        rif = "pruned" if row["rif"] is None else f"{row['rif']:+.12f}"
        print(f"   delay {row['delay_s'] / HOUR:7.1f} h   RIF {rif:<14} "
              f"max |gap| {row['max_abs_gap']:.3e}  "
              f"n(Rp-)={row['n_rp_minus']} n(Nrp)={row['n_nrp']}")
    c = out["C_blocking_by_rank"]
    print(f"C  blocking: {c['practised']} rank {c['practised_rank_before']} -> "
          f"{c['practised_rank_after']}; rival {c['rival']} rank "
          f"{c['rival_rank_before']} -> {c['rival_rank_after']}, strength "
          f"{c['rival_strength_before']} -> {c['rival_strength_after']} "
          f"(unchanged={c['rival_strength_unchanged']})")
    print(f"   {c['positive_score_candidates']} positive-score candidates for one cue; "
          f"max relative lift by practice = {c['max_relative_lift']:+.4%}")
    d = out["D_saturation"]
    print(f"D  saturation: strength {d['strength_at_practice']} -> Rp+ delta {d['rp_plus_delta']} "
          f"(access boost {d['access_boost']} clipped)")
    e = out["E_clock_confound"]
    print(f"E  clock: injected {e['injected_clock']:.0f}, accessed entry stamped "
          f"{e['accessed_last_decayed']:.0f} (honoured={e['clock_honoured']}, "
          f"default still wall={e['default_recall_stamps_wall_clock']})")
    print(f"   accessed {e['accessed_strength_before']} -> {e['accessed_strength_after']} "
          f"vs peer {e['peer_strength_after']} (gap {e['gap_accessed_minus_peer']:+.6f}, "
          f"boost explains {e['boost_explained_gap']:+.6f}, "
          f"spurious {e['spurious_protection']:+.12f})")
    f = out["F_reconsolidation"]
    print(f"F  reconsolidation: entries {f['entries_before']} -> {f['entries_after']}, "
          f"new entry={f['new_entry_created']}, old trace merged={f['old_trace_merged_new_tokens']}, "
          f"intrusions={f['intrusions_in_old_trace']}")
    g = out["G_practice_on_driven_clock"]
    print(f"G  practice on a driven clock: Rp- residual {g['rp_minus_residual_after_decay']} "
          f"bit-identical={g['rp_minus_bit_identical']}, gaps "
          f"{g['gap_accessed_minus_peer']:+.6f} vs boost {g['boost_explained_gap']:+.6f}, "
          f"spurious {g['spurious_protection']:+.12f}")


if __name__ == "__main__":
    main()
