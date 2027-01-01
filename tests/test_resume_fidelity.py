"""Resume fidelity (research direction 9): what a round-trip silently resets.

``IsonomeAgent.to_dict()`` / ``from_dict()`` promise "the agent can be
resumed with identical state — no learning lost".  A JSON round-trip in fact
keeps the *counters* and drops the *working state* they describe: the
attention registry is emptied (utilization 0 while ``chunks_active`` in the
payload says 9), the token-frequency model that surprisal is computed from is
reset (an identical string scores 3.79 before and 3.0 after), the reasoning
ledger is zeroed although ``RecursiveReasoningEngine.to_dict`` exists and is
never called, the lifecycle regresses to ``created``, and ``start()`` on the
restored agent re-runs ``_on_initialize`` and wipes the attention calibration
and calibrator that ``restore()`` had just recovered.

Each test pins one measurement from ``examples/resume_probe.py``.
"""

from __future__ import annotations

import json

import pytest

from examples.resume_probe import (
    inventory_cell,
    lifecycle_cell,
    reasoning_cell,
    registry_cell,
    surprisal_cell,
    trajectory_cell,
)
from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.cognition.reasoning import ConfidenceCalibrator, RecursiveReasoningEngine
from isonome.praxis.delegation import DelegationGate
from isonome.praxis.orchestrator import ActionOrchestrator


def _round_trip(agent: IsonomeAgent) -> tuple[dict, IsonomeAgent]:
    payload = json.loads(json.dumps(agent.to_dict()))
    return payload, IsonomeAgent.from_dict(payload)


def _agent(capacity: int = 512) -> IsonomeAgent:
    agent = IsonomeAgent(name="t", cognition=CognitionPillar(token_capacity=capacity))
    agent.start()
    return agent


@pytest.fixture(scope="module")
def registry() -> dict:
    return registry_cell()


@pytest.fixture(scope="module")
def surprisal() -> dict:
    return surprisal_cell()


@pytest.fixture(scope="module")
def trajectory() -> dict:
    return trajectory_cell()


@pytest.fixture(scope="module")
def reasoning() -> dict:
    return reasoning_cell()


@pytest.fixture(scope="module")
def lifecycle() -> dict:
    return lifecycle_cell()


@pytest.fixture(scope="module")
def inventory() -> dict:
    return inventory_cell()


# ── A: the context window is not in the payload ──────────────────


class TestContextWindow:
    def test_payload_says_nine_chunks_restore_gives_zero(self, registry):
        assert registry["payload_chunks_active"] == 9
        assert registry["before"]["chunk_count"] == 9
        assert registry["after"]["chunk_count"] == 0

    def test_tokens_and_utilization_reset(self, registry):
        assert registry["before"]["tokens_used"] == 87
        assert registry["after"]["tokens_used"] == 0
        assert registry["before"]["utilization"] == pytest.approx(0.169922, abs=1e-6)
        assert registry["after"]["utilization"] == 0.0

    def test_payload_has_no_token_count(self, registry):
        # It names chunks_active but never the tokens those chunks occupy.
        assert registry["payload_has_tokens_used"] is False
        assert registry["payload_attention_keys"] == [
            "calibration",
            "chunks_active",
            "compress_ratio",
            "gc_cycles",
            "token_capacity",
            "total_compressed",
            "total_kept",
            "total_pruned",
        ]

    def test_five_of_twenty_six_stats_keys_differ(self, registry):
        assert registry["stats_keys"] == 26
        assert registry["stats_keys_differing"] == 5
        assert set(registry["stats_diff"]) == {
            "chunks_active",
            "tokens_used",
            "utilization",
            "entropy_estimate",
            "enforcement.auto_gc_triggered",
        }

    def test_chunk_contents_are_not_recoverable(self):
        """Chunks themselves are absent from the payload, not just uncounted."""
        agent = _agent()
        for i in range(4):
            agent._cognition.add_context(f"a distinctive sentence number {i} about calibration")
        payload, restored = _round_trip(agent)
        blob = json.dumps(payload)
        assert "a distinctive sentence number" not in blob
        assert restored._cognition.attention.chunk_count == 0


# ── B: the surprisal model is reset ──────────────────────────────


class TestSurprisalModel:
    def test_token_frequencies_are_zero_after_resume(self, surprisal):
        assert surprisal["token_frequencies_before"] == 42
        assert surprisal["token_frequencies_after"] == 0
        assert surprisal["tokens_seen_before"] == 1230
        assert surprisal["tokens_seen_after"] == 0

    def test_identical_string_scores_lower_after_resume(self, surprisal):
        assert surprisal["surprisal_probe_before"] == pytest.approx(3.793484, abs=1e-5)
        assert surprisal["surprisal_probe_after"] == pytest.approx(3.0, abs=1e-6)
        assert surprisal["surprisal_ratio"] == pytest.approx(0.7908, abs=1e-3)

    def test_entropy_estimate_is_zero_after_resume(self, surprisal):
        assert surprisal["entropy_before"] == pytest.approx(3.782608, abs=1e-5)
        assert surprisal["entropy_after"] == 0.0

    def test_a_cold_model_scores_everything_at_the_constant(self):
        """After a resume the model is cold, so surprisal is a constant 3.0."""
        agent = _agent()
        cold = agent._cognition.attention
        assert cold._total_tokens_seen == 0
        assert cold._compute_surprisal("anything at all") == pytest.approx(3.0)
        assert cold._compute_surprisal("zzzz qqqq never seen before either") == pytest.approx(3.0)
        cold.add_chunk("unseen vocabulary item zero")
        assert cold._compute_surprisal("a different string") != pytest.approx(3.0)


# ── C: the trajectory diverges on the next tick ──────────────────


class TestTrajectoryDivergence:
    def test_first_divergent_tick_is_the_tick_after_checkpoint(self, trajectory):
        assert trajectory["first_divergent_tick"] == 9

    def test_resumed_agent_prunes_nothing_in_the_window(self, trajectory):
        assert trajectory["live_pruned_total"] == 9
        assert trajectory["resumed_pruned_total"] == 0

    def test_gc_cycles_diverge(self, trajectory):
        assert trajectory["live_gc_in_window"] == 3
        assert trajectory["resumed_gc_in_window"] == 2

    def test_utilization_at_the_end_differs(self, trajectory):
        assert trajectory["live_end"]["utilization"] == pytest.approx(0.164062, abs=1e-6)
        assert trajectory["resumed_end"]["utilization"] == pytest.approx(0.720703, abs=1e-6)


# ── D: the reasoning ledger is zeroed ────────────────────────────


class TestReasoningLedger:
    def test_seven_fields_are_lost(self, reasoning):
        assert reasoning["lost_count"] == 7
        assert set(reasoning["lost"]) == {
            "sessions",
            "total_nodes",
            "total_actions",
            "total_branches",
            "total_evidence",
            "avg_confidence",
            "avg_depth",
        }

    def test_values_before_and_after(self, reasoning):
        assert reasoning["before"]["sessions"] == 1
        assert reasoning["before"]["total_nodes"] == 94
        assert reasoning["before"]["total_branches"] == 93
        assert reasoning["before"]["total_evidence"] == 93
        assert reasoning["before"]["avg_confidence"] == pytest.approx(0.8515, abs=1e-4)
        assert reasoning["after"]["total_nodes"] == 0
        assert reasoning["after"]["avg_confidence"] == 0.0

    def test_payload_carries_only_the_tension_profile(self, reasoning):
        assert reasoning["payload_reasoning_keys"] == ["tension_profile"]

    def test_the_engine_serializer_would_carry_them(self, reasoning):
        """The serializer exists and holds stats; nothing in isonome calls it."""
        assert reasoning["engine_to_dict_keys"] == ["calibrator", "stats", "tension_profile"]

    def test_no_production_caller_of_reasoning_serializer(self):
        """A grep-level pin: the only callers are tests, not the pillar."""
        import pathlib

        root = pathlib.Path(__file__).resolve().parents[1] / "isonome"
        hits = []
        for path in root.rglob("*.py"):
            text = path.read_text()
            if "RecursiveReasoningEngine.to_dict" in text or "reasoning.to_dict(" in text:
                hits.append(str(path))
            if "RecursiveReasoningEngine.from_dict" in text:
                hits.append(str(path))
        assert hits == []

    def test_round_trip_of_the_engine_itself_preserves_the_ledger(self):
        """The loss is in the pillar's serialize, not in the engine."""
        engine = RecursiveReasoningEngine()
        engine.reason("decide whether to delegate")
        blob = json.loads(json.dumps(engine.to_dict()))
        restored = RecursiveReasoningEngine.from_dict(blob)
        assert restored._stats.sessions == engine._stats.sessions == 1
        assert restored._stats.total_nodes_created == engine._stats.total_nodes_created > 0
        assert restored._stats.total_branches_explored == engine._stats.total_branches_explored
        assert restored._stats.avg_plan_confidence == pytest.approx(engine._stats.avg_plan_confidence)


# ── E: lifecycle regresses and start() wipes the restore ─────────


class TestLifecycleAndStart:
    def test_payload_has_no_lifecycle(self, lifecycle):
        assert lifecycle["payload_has_lifecycle"] is False

    def test_lifecycle_regresses_to_created(self, lifecycle):
        assert lifecycle["at_checkpoint"]["lifecycle"] == "idle"
        assert lifecycle["after_restore"]["lifecycle"] == "created"

    def test_restore_keeps_counters_but_leaves_pillar_uninitialized(self, lifecycle):
        assert lifecycle["at_checkpoint"]["initialized"] is True
        assert lifecycle["after_restore"]["initialized"] is False
        assert lifecycle["after_restore"]["gc_cycles"] == 2
        assert lifecycle["after_restore"]["attention_ece"] == pytest.approx(0.42)
        assert lifecycle["after_restore"]["calibrator_predictions"] == 25

    def test_start_on_restored_agent_wipes_attention_and_calibrator(self, lifecycle):
        after = lifecycle["after_start_on_restored"]
        assert after["gc_cycles"] == 0
        assert after["attention_ece"] == 0.0
        assert after["calibrator_predictions"] == 0
        assert after["initialized"] is True

    def test_second_wipe_is_deterministic(self):
        agent = _agent()
        cal = agent._cognition.reasoning.calibrator
        for i in range(25):
            cal.record(0.7, i % 2 == 0)
        agent._cognition.attention._calibration_ece = 0.42
        _, restored = _round_trip(agent)
        assert restored._cognition.reasoning.calibrator.total_predictions == 25
        restored.start()
        assert restored._cognition.reasoning.calibrator.total_predictions == 0


# ── F: inventory + the delegation gate's calibrator ──────────────


class TestInventory:
    def test_eleven_of_seventy_seven_stat_keys_differ(self, inventory):
        assert inventory["flat_stat_keys"] == 77
        assert inventory["differing_keys"] == 11

    def test_differing_keys_are_the_three_wiped_groups(self, inventory):
        keys = set(inventory["diff"])
        assert keys == {
            "agent.lifecycle",
            "cognition.ticks_without_gc",
            "cognition.attention.chunks_active",
            "cognition.attention.tokens_used",
            "cognition.attention.utilization",
            "cognition.attention.entropy_estimate",
            "cognition.reasoning.sessions",
            "cognition.reasoning.total_nodes",
            "cognition.reasoning.total_actions",
            "cognition.reasoning.total_evidence",
            "cognition.reasoning.avg_confidence",
        }

    def test_delegation_gate_mode_flips_to_uncalibrated(self, inventory):
        gate = inventory["delegation_gate"]
        assert gate["payload_has_gate"] is True
        assert gate["live_mode"] == "OVERCONFIDENT"
        assert gate["restored_mode"] == "UNCALIBRATED"
        assert gate["restored_calibrator"] is False
        assert gate["restored_ece_threshold"] == pytest.approx(0.15)

    def test_gate_from_dict_accepts_a_calibrator_but_nobody_passes_one(self):
        cal = ConfidenceCalibrator()
        for i in range(60):
            cal.record(0.8, i % 5 == 0)
        gate = DelegationGate(calibrator=cal)
        orch = ActionOrchestrator()
        orch.set_delegation_gate(gate)
        restored = ActionOrchestrator.from_dict(json.loads(json.dumps(orch.to_dict())))
        assert restored._delegation_gate.compute_mode().name == "UNCALIBRATED"
        # attaching the calibrator by hand recovers the live mode
        restored._delegation_gate.set_calibrator(cal)
        assert restored._delegation_gate.compute_mode().name == "OVERCONFIDENT"
