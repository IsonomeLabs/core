"""Probe: does the fleet view predict which agent oscillates next?

DEP-011 phase 1 exit question (research/multi-agent-equilibrium.md): does the
fleet view predict which agent will oscillate next better than that agent's own
health score?

This script builds N real ``IsonomeAgent``s, perturbs them with random feedback
either independently or with a shared (common-mode) component, ticks them, and
scores three one-step-ahead predictors of "agent with the most sign reversals
in the next W ticks" against chance (1/N):

  fleet_worst  argmax per-agent RMS stress from FleetTensionView.summary()
  min_health   argmin EquilibriumHealthScore overall
  min_stress   argmax of the *calmest* agent (mean-reversion control)
  prev_top     the agent that oscillated most in the previous W ticks

Usage:
    python examples/fleet_view_probe.py --seeds 1 2 3 4 --ticks 200
"""

from __future__ import annotations

import argparse
import random

from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.equilibrium import FleetTensionView
from isonome.equilibrium.health import EquilibriumHealthScore
from isonome.mneme.pillar import MnemePillar
from isonome.praxis.pillar import PraxisPillar
from isonome.types import Feedback, Pillar


def make_agent(name: str) -> IsonomeAgent:
    agent = IsonomeAgent(
        name=name,
        cognition=CognitionPillar(),
        praxis=PraxisPillar(),
        mneme=MnemePillar(),
    )
    agent.engine._health_scorer = EquilibriumHealthScore()
    return agent


def run(seed: int, ticks: int, window: int, common_mode: bool, n_agents: int = 3):
    rng = random.Random(seed)
    agents = [make_agent(f"f{i}") for i in range(n_agents)]
    axis_ids = sorted(agents[0].engine._axes.keys())
    prev_delta = {(i, a): 0.0 for i in range(n_agents) for a in axis_ids}

    records = []
    for _ in range(ticks):
        common = {a: rng.uniform(-0.5, 0.5) for a in axis_ids} if common_mode else {}
        for agent in agents:
            for axis_id in axis_ids:
                signal = None
                if rng.random() < 0.5:
                    signal = rng.uniform(-0.6, 0.6)
                if common_mode and rng.random() < 0.5:
                    signal = (signal or 0.0) + common[axis_id]
                if signal is not None:
                    agent.engine.apply_feedback(
                        Feedback(
                            source=Pillar.COGNITION,
                            tension_axis_id=axis_id,
                            signal=max(-1.0, min(1.0, signal)),
                            reason="fleet probe",
                        )
                    )
        for agent in agents:
            agent.tick()

        reversals = [0] * n_agents
        for i, agent in enumerate(agents):
            for axis in agent.engine.snapshot().axes:
                delta = axis.position - axis.default_position
                if delta * prev_delta[(i, axis.id)] < 0:
                    reversals[i] += 1
                prev_delta[(i, axis.id)] = delta

        summary = FleetTensionView.from_agents(agents).summary()
        stress = [
            summary["stress"]["per_agent"][str(ag.identity.id)] for ag in agents
        ]
        health = [ag.engine.compute_health()["overall"] for ag in agents]
        records.append({"rev": reversals, "stress": stress, "health": health})

    hits = {k: 0 for k in ("fleet", "health", "min_stress", "persist")}
    n = 0
    for t in range(window, ticks - window):
        future = [
            sum(records[t + k]["rev"][i] for k in range(1, window + 1))
            for i in range(n_agents)
        ]
        if len(set(future)) == 1:
            continue
        truth = max(range(n_agents), key=lambda i: future[i])
        past = [
            sum(records[t - window + k]["rev"][i] for k in range(window))
            for i in range(n_agents)
        ]
        picks = {
            "fleet": max(range(n_agents), key=lambda i: records[t]["stress"][i]),
            "health": min(range(n_agents), key=lambda i: records[t]["health"][i]),
            "min_stress": min(range(n_agents), key=lambda i: records[t]["stress"][i]),
            "persist": max(range(n_agents), key=lambda i: past[i]),
        }
        n += 1
        for key, pick in picks.items():
            hits[key] += pick == truth
    return n, hits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--ticks", type=int, default=200)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--agents", type=int, default=3)
    args = parser.parse_args()

    for common_mode in (False, True):
        total_n = 0
        total = {k: 0 for k in ("fleet", "health", "min_stress", "persist")}
        for seed in args.seeds:
            n, hits = run(seed, args.ticks, args.window, common_mode, args.agents)
            total_n += n
            for key, value in hits.items():
                total[key] += value
        label = "COMMON-MODE" if common_mode else "INDEPENDENT"
        chance = 1.0 / args.agents
        print(f"{label}  windows={total_n}  chance={chance:.3f}")
        for key in ("fleet", "health", "min_stress", "persist"):
            print(f"  {key:>10}: {total[key] / total_n:.3f}")


if __name__ == "__main__":
    main()
