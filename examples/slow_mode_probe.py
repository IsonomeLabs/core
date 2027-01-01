"""Probe: is the slow-mode axis selection a property of the fleet or of noise?

DEP-013 asks the framework to derive the slow-mode axis weights the dashboard
fleet panel used to own (``median reversal-rate split``, weights
``1/(1+rate)`` over the selected half).  Moving the rule into the framework
raises the question the rule itself never answers: **on a fleet with no axis
structure, does the selected subset mean anything?**

Pre-registered question (declared before the run):

    Under the §2 i.i.d. noise regime (every axis of every agent receives one
    Feedback per tick with ``signal ~ U(-0.5, 0.5)``, confidence 1.0, 3 agents
    x 400 ticks x 8 axes), is the per-axis *selection frequency* over 20 seeds
    distinguishable from the binomial null in which every axis is selected
    with the same probability p = mean(n_selected)/8?

Decision rule (pre-registered):

    chi2 = sum_a (obs_a - 20 p)^2 / (20 p)  on df = 7;  alpha = 0.05 -> 14.07.
    chi2 > 14.07  =>  selection tracks axis structure (the rule is reading
                      something real under a symmetric load).
    Otherwise     =>  the slow-mode subset on an unstructured fleet is
                      sampling noise; the rule is a selector only when rates
                      differ by more than the window quantisation (~1/24).

Positive control (not part of the decision rule): the same fleet where 4 axes
are driven by an alternating ±0.5 signal (fast/oscillating) and 4 by a constant
+0.5 bias (monotone, no reversals).  If the rule cannot separate those, the
null result above would be a broken rule rather than a finding.  The same
control is also printed for the dashboard's original upper-median cut, which is
what found the defect the helper corrects: it selects 8/8 axes when four rates
are 0.0 and four are 1.0.

Also measured: how far the derived ``weighted_deviation`` sits from the plain
mean of |fleet_deviation| — i.e. whether a derived weighting changes any number
a reader would look at.

Usage:
    python examples/slow_mode_probe.py --ticks 400 --seeds 20 --agents 3
"""

from __future__ import annotations

import argparse
import random
from collections import Counter

from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.equilibrium import FleetTensionView, slow_mode_weights
from isonome.equilibrium.velocity import TensionVelocityTracker
from isonome.mneme.pillar import MnemePillar
from isonome.praxis.pillar import PraxisPillar
from isonome.types import Feedback

#: §2 noise regime: uniform(-amp, amp) per axis per tick.
REGISTERED_AMP = 0.5
REGISTERED_TICKS = 400
REGISTERED_SEEDS = 20
REGISTERED_AGENTS = 3

#: chi2 critical value, df = n_axes - 1 = 7, alpha = 0.05.
CHI2_CRIT_DF7 = 14.0671


def _make_agent(name: str) -> IsonomeAgent:
    agent = IsonomeAgent(
        name=name,
        cognition=CognitionPillar(),
        praxis=PraxisPillar(),
        mneme=MnemePillar(),
    )
    # Public binding: registers the engine's axes (iteration-047 setter).
    agent.engine.velocity_tracker = TensionVelocityTracker()
    return agent


def _tick_agent(
    agent: IsonomeAgent,
    signals: dict[str, float],
) -> None:
    for axis in agent.engine.axes:
        agent.engine.apply_feedback(
            Feedback(
                source=axis.pillar,
                tension_axis_id=axis.id,
                signal=signals[axis.id],
                confidence=1.0,
                reason="slow-mode probe",
            )
        )


def _run_fleet(
    seed: int,
    *,
    ticks: int,
    n_agents: int,
    amp: float,
    structured: bool,
) -> list[IsonomeAgent]:
    """Run one fleet; ``structured`` drives 4 axes alternately, 4 with bias."""
    rng = random.Random(seed)
    agents = [_make_agent(f"probe-{seed}-{i}") for i in range(n_agents)]
    axis_ids = sorted(a.id for a in agents[0].engine.axes)
    fast = set(axis_ids[: len(axis_ids) // 2])
    for tick in range(ticks):
        for agent in agents:
            if structured:
                flip = amp if tick % 2 == 0 else -amp
                signals = {a: (flip if a in fast else amp) for a in axis_ids}
            else:
                signals = {a: rng.uniform(-amp, amp) for a in axis_ids}
            _tick_agent(agent, signals)
    return agents


def _legacy_selection(
    rates: dict[str, float],
) -> tuple[list[str], dict[str, float]]:
    """The dashboard's original cut: upper median, ``rate <= median``.

    Kept here only to reproduce the defect the helper corrects (iteration-047)
    — it is not used by the framework.
    """
    ids = sorted(rates)
    sorted_rates = sorted(rates.values())
    median = sorted_rates[len(sorted_rates) // 2] if sorted_rates else 0.0
    selected = [a for a in ids if rates[a] <= median]
    raw = {a: (1.0 / (1.0 + rates[a])) if a in selected else 0.0 for a in ids}
    total = sum(raw.values())
    return selected, {a: (raw[a] / total if total > 0 else 0.0) for a in ids}


def _deviation_gap(agents: list[IsonomeAgent]) -> tuple[float, float, float]:
    """(weighted_deviation, plain_mean_of_abs_dev, |derived - plain|)."""
    view = FleetTensionView.from_agents(agents, derive_weights=True)
    dev = view.weighted_deviation()
    per_axis = view.fleet_deviation()
    plain = sum(abs(v) for v in per_axis.values()) / len(per_axis) if per_axis else 0.0
    return dev, plain, abs(dev - plain)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", type=int, default=REGISTERED_TICKS)
    parser.add_argument("--seeds", type=int, default=REGISTERED_SEEDS)
    parser.add_argument("--agents", type=int, default=REGISTERED_AGENTS)
    parser.add_argument("--amp", type=float, default=REGISTERED_AMP)
    args = parser.parse_args()

    selection_counts: Counter[str] = Counter()
    legacy_n_selected: Counter[int] = Counter()
    n_selected: Counter[int] = Counter()
    ties: Counter[int] = Counter()
    uniform = 0
    clean = 0
    gaps: list[float] = []
    rate_spread: list[float] = []
    axis_ids: list[str] = []

    for seed in range(args.seeds):
        agents = _run_fleet(
            seed,
            ticks=args.ticks,
            n_agents=args.agents,
            amp=args.amp,
            structured=False,
        )
        sel = slow_mode_weights(agents)
        axis_ids = list(sel.rates)
        for a in sel.selected:
            selection_counts[a] += 1
        legacy_selected, _ = _legacy_selection(dict(sel.rates))
        legacy_n_selected[len(legacy_selected)] += 1
        n_selected[sel.n_selected] += 1
        ties[sel.ties_at_boundary] += 1
        uniform += int(sel.uniform_weights)
        clean += int(sel.clean_split)
        rate_spread.append(max(sel.rates.values()) - min(sel.rates.values()))
        gaps.append(_deviation_gap(agents)[2])

    n_axes = len(axis_ids)
    total_selected = sum(selection_counts.values())
    p_hat = total_selected / (args.seeds * n_axes) if n_axes else 0.0
    expected = args.seeds * p_hat
    chi2 = (
        sum((selection_counts[a] - expected) ** 2 for a in axis_ids) / expected
        if expected > 0
        else 0.0
    )

    print("== Regime N: i.i.d. noise, no axis structure ==")
    print(
        f"seeds={args.seeds} ticks={args.ticks} agents={args.agents} "
        f"amp={args.amp} axes={n_axes}"
    )
    print(f"selection frequency per axis (of {args.seeds} seeds):")
    for a in sorted(axis_ids, key=lambda k: (-selection_counts[k], k)):
        print(
            f"  {a:24s} {selection_counts[a]:3d}  ({selection_counts[a] / args.seeds:.2f})"
        )
    print("n_selected distribution:", dict(sorted(n_selected.items())))
    print(
        "legacy (upper-median) n_selected distribution:",
        dict(sorted(legacy_n_selected.items())),
    )
    print("ties_at_boundary distribution:", dict(sorted(ties.items())))
    print(f"uniform_weights (plain mean) seeds: {uniform}/{args.seeds}")
    print(f"clean_split (exactly half, no tie) seeds: {clean}/{args.seeds}")
    print(
        f"rate spread max-min: mean {sum(rate_spread) / len(rate_spread):.4f}  "
        f"min {min(rate_spread):.4f}  max {max(rate_spread):.4f}"
    )
    print(
        f"p_hat={p_hat:.4f} expected={expected:.2f} chi2={chi2:.3f} "
        f"(df={max(n_axes - 1, 0)}, crit={CHI2_CRIT_DF7:.2f})"
    )
    decision = (
        "STRUCTURED" if chi2 > CHI2_CRIT_DF7 else "NOT DISTINGUISHABLE FROM NOISE"
    )
    print(f"selection decision: {decision}")
    print(
        f"|weighted_deviation - plain mean|: mean {sum(gaps) / len(gaps):.4f} "
        f"max {max(gaps):.4f}"
    )

    # Positive control: alternating vs constant-bias axes.
    ctrl_counts: Counter[str] = Counter()
    ctrl_n: Counter[int] = Counter()
    ctrl_legacy_n: Counter[int] = Counter()
    ctrl_rates: list[dict[str, float]] = []
    for seed in range(min(args.seeds, 5)):
        agents = _run_fleet(
            seed,
            ticks=args.ticks,
            n_agents=args.agents,
            amp=args.amp,
            structured=True,
        )
        sel = slow_mode_weights(agents)
        ctrl_rates.append(sel.rates)
        for a in sel.selected:
            ctrl_counts[a] += 1
        ctrl_n[sel.n_selected] += 1
        legacy_selected, _ = _legacy_selection(dict(sel.rates))
        ctrl_legacy_n[len(legacy_selected)] += 1
    print("\n== Control: alternating (fast) vs constant bias (slow) ==")
    for a in sorted(axis_ids, key=lambda k: (-ctrl_counts[k], k)):
        print(f"  {a:24s} selected {ctrl_counts[a]}/{min(args.seeds, 5)}")
    print("n_selected distribution:", dict(sorted(ctrl_n.items())))
    print(
        "legacy (upper-median) n_selected distribution:",
        dict(sorted(ctrl_legacy_n.items())),
    )
    lo = min(sum(r[a] for r in ctrl_rates) / len(ctrl_rates) for a in axis_ids)
    hi = max(sum(r[a] for r in ctrl_rates) / len(ctrl_rates) for a in axis_ids)
    print(f"mean rates: {lo:.4f} -> {hi:.4f}")
    print("\nMDE-free decision rule pre-registered in the docstring above.")


if __name__ == "__main__":  # pragma: no cover
    main()
