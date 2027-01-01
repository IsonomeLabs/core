# Iteration 048: does the damping ordering of per-axis authority transfer out of regime? (DEP-021)

**Date**: 2027-01-01
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: iteration-046 (`filter_interventions_by_axis`), iteration-045 (`TensionSafetyFilter`), DEP-021 (registered scope)
**Advances**: DEP-021 — the exit question is answered ("transfers", with one named caveat); no predictor is shipped (phase 2 decision stays with the framework team).

## Summary

Iteration-046 measured the band filter's per-axis intervention rate at **one**
point of one regime — band 0.8, §2 i.i.d. noise, 20 seeds x 400 ticks — and
found the eight axes hit at 10.15%–15.56%, ordered by `axis.damping`
(Spearman rho = -0.905 as quoted there; -0.976 with tie-averaged ranks, see
"What this corrects"). Eight points in one regime can be ordered by almost
anything, so DEP-021 registered the exit question:

> does the damping ordering predict per-axis authority **out of regime** —
> a different band width, different drive statistics?

This iteration answers it with a pre-registered 2x2 grid (band 0.8 / 1.0 x
i.i.d. ±0.5 / coherent ±0.5, 20 seeds x 400 ticks per cell, 64,000 steps per
cell) and the decision rule declared before the run:

- **rho floor**: `Spearman(damping, rate) <= -0.90` in every cell, exact
  two-sided permutation p over the 8! = 40,320 assignments of the eight
  authority numbers to the eight dampings (an asymptotic p at n = 8 would be
  the weak link, not the measurement);
- **reversal rule**: no pair of axes whose dampings differ by >= 0.10 may
  reverse order in any cell.

**Verdict: TRANSFERS.** rho is -0.976, -1.000, -0.952, -0.957 across the four
cells (p = 0.0003, 0.0001, 0.0012, 0.0012); all eight observed reversals are
pairs with a damping gap of 0.05 (sequential_parallel 0.30 vs
divergent_convergent 0.35) or 0.00 (the three axes that share damping 0.40).
So a damping-keyed **ranking** of per-axis authority is justified out of
regime; a damping-keyed **level** is not (the aggregate rate moves 13.33% ->
11.45% with the band and 13.33% -> 13.92% with the drive, and the per-axis
rate is not a function of damping alone).

Incidentally the probe re-measures the iteration-046 registered cell to the
digit — 8,533 / 64,000 = 13.3333%, per-axis counts identical — so the grid is
anchored to the earlier measurement rather than to a re-implementation.

## Problem

The registered cell gave one ordering (sequential_parallel > divergent_convergent
> specific_general > verify_execute > explore_exploit > consolidate_prune >
shallow_deep > autonomy_safety) and one correlation (-0.905 / -0.976) at one
band and one drive. DEP-021's exit question is whether that ordering is a
property of the axes (damping = step size, room = 1 - damping) or of the
regime — i.e. whether a consumer may *predict* the per-axis cost of a tighter
band instead of measuring it. The suggested scope was explicit: re-run the
probe at a second band (1.0) and a second drive (coherent ±0.5), report the
Spearman rho in each, and take a transfer or a "per-axis measurement is
irreducible" as the answer.

## What was built

1. **`examples/axis_authority_probe.py`** — the pre-registered grid probe:
   4 cells x (band, drive), per-seed
   per-axis intervention counts from `engine.filter_interventions_by_axis`,
   per-axis rate = mean over seeds of `count / ticks` with an across-seed SE
   (not a binomial SE: ticks within a seed are autocorrelated, and the
   measured per-seed sd is ~2.3x the binomial one at the registered cell),
   `rho(damping, rate)` with exact permutation p, the candidate predictor
   `room / band_width`, pairwise cross-cell Spearman / Kendall tau, and the
   pre-registered decision. Dataclasses (`AxisAuthority`, `CellResult`,
   `Reversal`, `AcrossCells`, `Decision`) so `--json` is the same object the
   decision reads; ruff + mypy clean.
2. **`isonome/utils/rankstats.py`** — one shared implementation of
   `average_ranks`, `spearman`, `kendall_tau`, `permutation_p`. It replaces
   the private copies in `isonome/cognition/metacognition.py` (which now
   imports them; `_spearman` / `_average_ranks` remain as aliases for the
   pillar's call sites, `_pearson` is gone with its only caller, the unused
   `math` import is gone). The probe imports the same functions, so the
   "rho = ..." in a probe print and `range_rho` in the pillar cannot disagree
   about ties again.
3. `tests/test_rankstats.py` (29) and `tests/test_axis_authority_probe.py`
   (16, including the registered grid and the iteration-046 count snapshot).

## Measured — the 2x2 grid

Pre-registered run: `python examples/axis_authority_probe.py --ticks 400
--seeds 20` (band filter, project mode, amp 0.5, 20 seeds x 400 ticks = 8,000
steps per axis, 64,000 per cell).

| cell | aggregate rate | rho(damping, rate) | exact p | rho(room/width, rate) |
|---|---|---|---|---|
| band 0.8, i.i.d. ±0.5 | 13.333% (8,533) | **-0.976** | 0.0003 | 0.976 |
| band 0.8, coherent ±0.5 | 13.919% | **-1.000** | 0.0001 | 1.000 |
| band 1.0, i.i.d. ±0.5 | 11.450% | **-0.952** | 0.0012 | 0.922 |
| band 1.0, coherent ±0.5 | 11.952% | **-0.957** | 0.0012 | 1.000 |

Per-axis rate (%, across-seed SE 0.66–1.18 pp) and the band width the axis
actually gets (`band_bounds`, clip-intersected):

| axis | damping | width @0.8 | rate @0.8 iid | rate @0.8 coh | width @1.0 | rate @1.0 iid | rate @1.0 coh |
|---|---|---|---|---|---|---|---|
| sequential_parallel | 0.30 | 1.60 | 15.56 | 16.35 | 1.90 | 13.30 | 13.93 |
| divergent_convergent | 0.35 | 1.50 | 15.44 | 16.25 | 1.70 | **13.99** | **14.29** |
| specific_general | 0.40 | 1.60 | 14.41 | 14.18 | 2.00 | 11.58 | 11.46 |
| verify_execute | 0.40 | 1.60 | 13.94 | 14.18 | 2.00 | 11.40 | 11.46 |
| explore_exploit | 0.40 | 1.60 | 13.09 | 14.18 | 1.85 | 11.19 | 12.36 |
| consolidate_prune | 0.45 | 1.60 | 12.44 | 13.08 | 1.90 | 10.89 | 11.20 |
| shallow_deep | 0.50 | 1.60 | 11.64 | 11.98 | 1.80 | 10.21 | 10.84 |
| autonomy_safety | 0.60 | 1.40 | 10.15 | 11.18 | 1.60 | 9.05 | 10.08 |

Cross-cell agreement of the rate vectors: Spearman 0.898–0.976, Kendall tau
0.764–0.945; the only pair that ever swaps is
`divergent_convergent` / `sequential_parallel`.

### Readings

- **The ordering is a damping ordering, and it survives the band and the
  drive.** In every cell the rank correlation is <= -0.95 and the exact
  permutation p (all 8! assignments) is <= 0.0012. At n = 8 the exchangeability
  null is the honest test: an ordering this clean arises from 6 to 48 of the
  40,320 assignments.
- **The one swap is the one pair within a 0.05 damping gap, and it is not
  resolvable.** `sequential_parallel` (0.30) > `divergent_convergent` (0.35)
  at band 0.8 (15.56% vs 15.44%, 0.12 pp ≈ 0.15 of a combined SE) and the
  reverse at band 1.0 (13.30% vs 13.99%, 0.69 pp ≈ 0.8 SE). The band clip
  explains the sign: at band 0.8 `divergent_convergent`'s upper bound is
  clipped to +1.00 (its default is +0.30) so its band is 1.50 wide, the
  narrowest of the eight except `autonomy_safety`; at band 1.0 it regains
  [-0.70, +1.00] = 1.70. Neither cell resolves the pair, so the pre-registered
  rule treats it as the 0.05-gap pair it is — and it is the only pair in the
  grid whose damping gap is below 0.10 *and* whose rates are not tied.
- **Width is second-order.** Normalising the reach by the band width
  (`room / band_width`) does not improve the rank correlation: 0.922–1.000 vs
  0.952–1.000 for damping alone. The width term moves `explore_exploit`
  (1.60 -> 1.85 wide at band 1.0) ahead of its damping class in the
  prediction, which the data does not support (observed 11.19% at band 1.0
  i.i.d., below `specific_general` 11.58%). Damping alone is the better of
  the two candidates on this grid.
- **The level is not damping-predictable.** Aggregate rate falls 13.33% ->
  11.45% as the band widens 0.8 -> 1.0 (i.i.d.) and rises 13.33% -> 13.92%
  under the coherent drive; `autonomy_safety` is 10.15% in the registered cell,
  11.18% coherent at the same band, 9.05% at band 1.0. A damping predictor can
  say *which axis is hit more often* in an untried band or drive; it cannot
  say *how often* without the band and the drive (those are two-point
  measurements, not a model).
- **Coherent drive ties the three 0.40 axes exactly.** A shared shock makes
  `specific_general`, `verify_execute` and `explore_exploit` read identical
  rates to 4 decimals at both bands (14.175% / 11.463%): their geometries are
  identical under a common signal, so the equal-damping class is exactly
  equal, not merely equal in order. The 0.30/0.35 pair is the only
  damping-near pair with distinct geometry.
- **Exit answer for DEP-021**: the damping ordering *does* transfer out of
  regime (TRANSFERS under the pre-registered rule); a predictor keyed on
  damping is rank-justified; a per-axis *rate* still needs the band and the
  drive, so "predict the cost" is only a rank statement. Recommended phase 2
  (not done here, not shipped): if a predictor is ever wanted, it should be
  `rank ~ damping` with a band- and drive-dependent level, and it must be
  validated against `filter_interventions_by_axis` in the regime it is used.

## What this corrects

- **iteration-046's rho = -0.905 was a tie-breaking artifact.** Three axes
  share damping 0.40; breaking that tie by input order (an arbitrary 3/4/5)
  gives exactly -0.9048, which is the published number. Spearman is defined
  on average ranks (4, 4, 4 for those three); the same counts give -0.9759.
  Direction and conclusion are unchanged, and the probe now prints the
  tie-averaged value and the exact permutation p. `isonome.utils.rankstats`
  is the single implementation from now on (the metacognition pillar's
  `range_rho` uses it too), so the convention cannot drift per-pillar again.
- The probe's per-axis SE is the across-seed standard error, not the binomial
  one: at the registered cell the per-seed sd of `sequential_parallel` is
  ~2.3x the binomial sd (per-seed rate sd 0.042 vs `sqrt(p(1-p)/400)` =
  0.018), because a seed's ticks are autocorrelated. That is why the table's SE is ~0.8 pp rather than
  the 0.38 pp a binomial n = 8,000 would suggest; the between-axis spreads
  quoted above use the larger, honest one.

## Tests

45 new tests, all passing:

- `tests/test_rankstats.py` (29): average ranks with and without ties (the
  registered dampings give 1, 2, 4, 4, 4, 6, 7, 8), Spearman perfect
  ±1 / monotone-invariance / tie-averaged value -0.9759 / degenerate inputs
  return None / length mismatch, Kendall tau-b concordance-discordance and
  ties, exact permutation p = 2/8! for a monotone ordering, two-sidedness,
  noise ordering p > 0.10, 9 axes not enumerated, the metacognition aliases are
  the shared functions, and `range_rho`'s path unchanged.
- `tests/test_axis_authority_probe.py` (16): `run_cell` geometry (8 axes,
  steps = seeds x ticks x 8, sum of per-axis rates = 8 x aggregate rate,
  damping/room against the engine), clip-intersected band width at both bands,
  determinism, distinct coherent sequence, **the registered cell reproduces
  iteration-046's counts exactly** (8,533 interventions; rho -0.9759),
  reversal detection / ties / identical cells, the three decision branches
  (TRANSFERS, REGIME-DEPENDENT via a 0.10-gap swap, same-damping swap does
  not break transfer), the float-threshold case, and the full registered grid
  verdicts.

One test found a real defect in the probe's own decision rule: `0.60 - 0.50`
is `0.09999999999999998` in binary floating point, so a bare
`gap >= DAMPING_GAP` would have classified a 0.10-gap reversal as below the
threshold. The comparison is now `>= DAMPING_GAP - 1e-9` and has its own test.

Full suite: **2852 passed, 4 skipped, 1 failed** —
`tests/test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax`, the
pre-existing env-only failure (mujoco checked before jax in this container).
`ruff check` / `ruff format --check` / `mypy` clean on every file touched
(`isonome/utils/rankstats.py`, `isonome/utils/__init__.py`,
`isonome/cognition/metacognition.py`, `examples/axis_authority_probe.py`).

## What this does not do

- **No predictor is shipped and no controller reads damping.** DEP-021's
  "do not" list: no predictor fitted to the eight registered points, no change
  to the band / deadband 0.3 / clip 1.0, no per-axis counters beyond
  iteration-046's `filter_interventions_by_axis`.
- **No certificate.** DEP-020 P4 (reachability / multiple-Lyapunov, and the
  DEP-020 band/relay safety case) is untouched.
- **Only two bands and two drives.** band 0.6 (tighter than registered) and
  coherent ±1.0 were in the existing probe's secondary list but not in this
  grid; the transfer claim is at bands 0.8 and 1.0, amp 0.5, project mode.
  Reject mode is not tested for transfer.
- **No per-axis level model.** The two-point band and drive dependence above
  is descriptive (two numbers each), not a fitted model, and is exactly the
  "do not fit a predictor to eight points" boundary.
- **The dashboard is not updated.** Role B can read the new probe's numbers
  from `iterations/iteration-048-axis-authority-transfer.md`; nothing on the
  dashboard's SAFETY ENVELOPE / BAND FILTER panels consumes `rho` yet, and
  no panel should hard-code a predictor.

## Files

- `examples/axis_authority_probe.py` — the grid probe (new).
- `isonome/utils/rankstats.py` — shared rank statistics (new).
- `isonome/utils/__init__.py` — exports them.
- `isonome/cognition/metacognition.py` — imports the shared helpers; removes
  the local `_average_ranks` / `_pearson` / `_spearman` copies and the
  `math` import that went with `_pearson`.
- `tests/test_rankstats.py` — 29 tests (new).
- `tests/test_axis_authority_probe.py` — 16 tests (new).
