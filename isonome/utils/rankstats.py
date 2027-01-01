"""Rank statistics shared by analysis probes and the metacognition pillar.

One implementation of the three rank measures the framework's claims are
phrased in, so a probe that reports "Spearman rho = -0.95, exact permutation
p = 0.001" and the metacognition pillar's ``range_rho`` compute the same
number with the same tie convention:

- ``average_ranks`` — 1-based ranks, tied values share their average rank
  (the convention ``Spearman`` is defined with; without it, three axes that
  share a damping get an arbitrary 3/4/5 and the correlation is invented).
- ``spearman`` — Pearson on ``average_ranks``; ``None`` when either input is
  degenerate (constant) or the lengths differ.
- ``kendall_tau`` — tau-b, ties in either vector counted as ties.
- ``permutation_p`` — exact two-sided permutation p-value for ``spearman``:
  it enumerates every assignment of ``values`` to ``keys`` (8! = 40,320 at
  eight axes) rather than trusting an asymptotic normal approximation at
  n = 8, where the tail is not normal.

This module is pure: no framework types, no state.
"""

from __future__ import annotations

import itertools
import math

__all__ = ["average_ranks", "kendall_tau", "permutation_p", "spearman"]


def average_ranks(values: list[float]) -> list[float]:
    """Rank values ascending, assigning tied values their average rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0  # ranks are 1-based
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float | None:
    """Spearman rank correlation (tie-averaged); ``None`` if undefined."""
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    rx = average_ranks(xs)
    ry = average_ranks(ys)
    n = len(rx)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((x - mx) * (y - my) for x, y in zip(rx, ry))
    dx = sum((x - mx) ** 2 for x in rx)
    dy = sum((y - my) ** 2 for y in ry)
    if dx <= 0.0 or dy <= 0.0:
        return None
    return num / math.sqrt(dx * dy)


def kendall_tau(xs: list[float], ys: list[float]) -> float | None:
    """Kendall tau-b over all pairs; ties in either vector count as ties."""
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    concordant = discordant = ties_x = ties_y = 0
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx == 0.0 and dy == 0.0:
                ties_x += 1
                ties_y += 1
            elif dx == 0.0:
                ties_x += 1
            elif dy == 0.0:
                ties_y += 1
            elif (dx > 0) == (dy > 0):
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt(
        (concordant + discordant + ties_x) * (concordant + discordant + ties_y)
    )
    if denom <= 0.0 or concordant + discordant == 0:
        return None
    return (concordant - discordant) / denom


def permutation_p(
    keys: list[float], values: list[float], *, max_n: int = 8
) -> float | None:
    """Exact two-sided permutation p for ``spearman(keys, values)``.

    Enumerates every permutation of ``values`` against the fixed ``keys`` and
    returns the fraction with ``|rho| >= |observed|``.  Returns ``None`` when
    n > ``max_n`` (the enumeration is n!) or the observed rho is undefined.
    """
    observed = spearman(keys, values)
    if observed is None or len(keys) > max_n:
        return None
    n = len(keys)
    hits = 0
    total = 0
    for perm in itertools.permutations(range(n)):
        total += 1
        rho = spearman(keys, [values[i] for i in perm])
        if rho is not None and abs(rho) >= abs(observed) - 1e-12:
            hits += 1
    return hits / total
