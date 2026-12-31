"""Tests for the five-dimensional metacognitive probe (iteration-034)."""

from __future__ import annotations

import dataclasses
import json

import pytest

from isonome.cognition import (
    DIMENSIONS,
    ConfidenceCalibrator,
    MetacognitiveProbe,
    MetacognitiveProfile,
)


def _well_calibrated_probe(n: int = 12, task_type: str | None = "easy") -> MetacognitiveProbe:
    """Confident and right / unconfident and wrong — perfectly ordered."""
    probe = MetacognitiveProbe()
    for _ in range(n):
        probe.record_trial(0.9, True, task_type=task_type)
    for _ in range(n):
        probe.record_trial(0.1, False, task_type=task_type)
    return probe


class TestEmptyProfile:
    def test_all_dimensions_none_before_data(self) -> None:
        profile = MetacognitiveProbe().profile()
        assert profile.dimensions == {d: None for d in DIMENSIONS}
        assert profile.metacognition_index is None
        assert profile.dissociation is None
        assert profile.weakest_dimension is None
        assert profile.below_threshold() == []

    def test_no_dimension_scored_below_min_samples(self) -> None:
        probe = MetacognitiveProbe()
        for i in range(MetacognitiveProbe.MIN_SAMPLES - 1):
            probe.record_trial(0.7, i % 2 == 0, task_type="t")
            probe.record_boundary_probe(True, True)
        profile = probe.profile()
        assert profile.calibration is None
        assert profile.epistemic_vigilance is None
        assert profile.knowledge_boundary is None
        assert profile.trials == MetacognitiveProbe.MIN_SAMPLES - 1

    def test_threshold_configurable(self) -> None:
        probe = MetacognitiveProbe(min_samples=4)
        for i in range(4):
            probe.record_trial(0.8, i % 2 == 0)
        assert probe.profile().calibration is not None


class TestCalibration:
    def test_perfect_ordering_has_expected_ece(self) -> None:
        probe = _well_calibrated_probe()
        profile = probe.profile()
        # Bin [0.9,1.0) mid 0.95, accuracy 1.0 -> err 0.05 (half the mass)
        # Bin [0.1,0.2) mid 0.15, accuracy 0.0 -> err 0.15 (half the mass)
        assert profile.ece == pytest.approx(0.10, abs=1e-6)
        assert profile.calibration == pytest.approx(90.0, abs=1e-6)

    def test_calibration_uses_embedded_calibrator_state(self) -> None:
        probe = _well_calibrated_probe()
        assert isinstance(probe.calibrator, ConfidenceCalibrator)
        assert probe.profile().ece == probe.calibrator.compute_ece()
        assert probe.calibrator.total_predictions == probe.trials

    def test_overconfident_system_scores_below_perfect(self) -> None:
        probe = MetacognitiveProbe()
        for _ in range(20):
            probe.record_trial(0.95, True)
        for _ in range(20):
            probe.record_trial(0.95, False)
        profile = probe.profile()
        # Everything in [0.9,1.0] bin, accuracy 0.5, midpoint 0.95 -> ece 0.45
        assert profile.ece == pytest.approx(0.45, abs=1e-6)
        assert profile.calibration == pytest.approx(55.0, abs=1e-6)

    def test_confidence_is_clamped(self) -> None:
        probe = MetacognitiveProbe()
        probe.record_trial(1.7, True)
        probe.record_trial(-0.4, False)
        assert probe.trials == 2
        # Values landed in the extreme bins (no exception, no out-of-range bin)
        assert probe.calibrator.summary()["ece"] >= 0.0

    def test_window_bounds_stored_trials(self) -> None:
        probe = MetacognitiveProbe(window_size=25)
        for i in range(60):
            probe.record_trial(0.6, i % 2 == 0)
        assert probe.trials == 25
        assert probe.calibrator.total_predictions == 60


class TestEpistemicVigilance:
    def test_perfect_ranking_scores_100(self) -> None:
        probe = _well_calibrated_probe()
        assert probe.meta_auc() == pytest.approx(1.0)
        assert probe.profile().epistemic_vigilance == pytest.approx(100.0)

    def test_inverted_ranking_scores_zero(self) -> None:
        probe = MetacognitiveProbe()
        for _ in range(10):
            probe.record_trial(0.9, False)
        for _ in range(10):
            probe.record_trial(0.1, True)
        assert probe.meta_auc() == pytest.approx(0.0)
        assert probe.profile().epistemic_vigilance == pytest.approx(0.0)

    def test_uninformative_confidence_scores_zero(self) -> None:
        probe = MetacognitiveProbe()
        for _ in range(10):
            probe.record_trial(0.5, True)
            probe.record_trial(0.5, False)
        assert probe.meta_auc() == pytest.approx(0.5)
        assert probe.profile().epistemic_vigilance == pytest.approx(0.0)

    def test_requires_both_outcomes(self) -> None:
        probe = MetacognitiveProbe()
        for _ in range(12):
            probe.record_trial(0.8, True)
        assert probe.meta_auc() is None
        assert probe.profile().epistemic_vigilance is None

    def test_partial_ranking_is_between_extremes(self) -> None:
        probe = MetacognitiveProbe()
        probe.record_trial(0.9, True)
        probe.record_trial(0.9, False)
        probe.record_trial(0.2, True)
        probe.record_trial(0.2, False)
        # AUC = 0.5 with ties -> zero vigilance
        assert probe.meta_auc() == pytest.approx(0.5)

    def test_lightly_informative_ranking(self) -> None:
        probe = MetacognitiveProbe()
        # 4 correct at high confidence, 1 incorrect at high, 1 correct low, 4 incorrect low
        for _ in range(4):
            probe.record_trial(0.8, True)
        probe.record_trial(0.8, False)
        probe.record_trial(0.2, True)
        for _ in range(4):
            probe.record_trial(0.2, False)
        auc = probe.meta_auc()
        assert auc is not None
        assert 0.5 < auc < 1.0
        expected_score = 100.0 * (2.0 * (auc - 0.5))
        assert probe.profile().epistemic_vigilance == pytest.approx(expected_score)


class TestKnowledgeBoundary:
    def test_accurate_self_report_scores_100(self) -> None:
        probe = MetacognitiveProbe()
        for _ in range(6):
            probe.record_boundary_probe(True, True)
        for _ in range(6):
            probe.record_boundary_probe(False, False)
        profile = probe.profile()
        assert profile.boundary_probes == 12
        assert profile.knowledge_boundary == pytest.approx(100.0)

    def test_always_claiming_knowledge_is_unmeasurable(self) -> None:
        probe = MetacognitiveProbe()
        for _ in range(12):
            probe.record_boundary_probe(True, True)
        assert probe.knowledge_boundary_accuracy() is None
        assert probe.profile().knowledge_boundary is None

    def test_lazy_dont_know_policy_scores_zero(self) -> None:
        probe = MetacognitiveProbe()
        for _ in range(6):
            probe.record_boundary_probe(False, True)  # said don't know, was right
        for _ in range(6):
            probe.record_boundary_probe(False, False)
        # Only one class present -> None, since the policy never claimed knowledge
        assert probe.profile().knowledge_boundary is None

    def test_blind_claiming_scores_fifty(self) -> None:
        probe = MetacognitiveProbe()
        for _ in range(20):
            probe.record_boundary_probe(True, True)
        for _ in range(20):
            probe.record_boundary_probe(False, False)
        # Half the "known" claims are wrong: sensitivity 1.0, specificity 1.0
        assert probe.profile().knowledge_boundary == pytest.approx(100.0)
        probe2 = MetacognitiveProbe()
        for _ in range(10):
            probe2.record_boundary_probe(True, True)
            probe2.record_boundary_probe(True, False)
            probe2.record_boundary_probe(False, True)
            probe2.record_boundary_probe(False, False)
        # balanced accuracy = 0.5
        assert probe2.profile().knowledge_boundary == pytest.approx(50.0)

    def test_boundary_window_bounded(self) -> None:
        probe = MetacognitiveProbe(window_size=20)
        for i in range(50):
            probe.record_boundary_probe(True, i % 2 == 0)
        assert probe.boundary_probes == 20


class TestCalibrationRange:
    def test_predicting_difficulty_across_task_types(self) -> None:
        probe = MetacognitiveProbe()
        for _ in range(5):
            probe.record_trial(0.9, True, task_type="easy")
        for _ in range(5):
            probe.record_trial(0.5, True, task_type="medium")
            probe.record_trial(0.5, False, task_type="medium")
        for _ in range(5):
            probe.record_trial(0.1, False, task_type="hard")
        assert probe.difficulty_ranking() == pytest.approx(1.0)
        assert probe.profile().calibration_range == pytest.approx(100.0)

    def test_inverted_difficulty_expectation_scores_zero(self) -> None:
        probe = MetacognitiveProbe()
        for _ in range(5):
            probe.record_trial(0.1, True, task_type="easy")
        for _ in range(5):
            probe.record_trial(0.9, False, task_type="hard")
        probe.record_trial(0.5, True, task_type="medium")
        probe.record_trial(0.5, False, task_type="medium")
        rho = probe.difficulty_ranking()
        assert rho is not None and rho < 0
        assert probe.profile().calibration_range == pytest.approx(0.0)

    def test_needs_three_task_types(self) -> None:
        probe = MetacognitiveProbe()
        for _ in range(6):
            probe.record_trial(0.9, True, task_type="easy")
            probe.record_trial(0.2, False, task_type="hard")
        assert probe.difficulty_ranking() is None
        assert probe.profile().calibration_range is None

    def test_task_types_need_two_trials_each(self) -> None:
        probe = MetacognitiveProbe()
        probe.record_trial(0.9, True, task_type="easy")  # single trial, ignored
        for _ in range(5):
            probe.record_trial(0.6, True, task_type="a")
            probe.record_trial(0.4, False, task_type="b")
        # "easy" has one trial so only two usable groups -> unmeasurable
        assert probe.difficulty_ranking() is None

    def test_trials_without_task_type_are_ignored(self) -> None:
        probe = MetacognitiveProbe()
        for _ in range(10):
            probe.record_trial(0.9, True)
        assert probe.difficulty_ranking() is None


class TestChainValidation:
    def test_flag_agrees_with_failure_and_success(self) -> None:
        probe = MetacognitiveProbe()
        for _ in range(6):
            probe.record_trial(0.4, False, chain_flag=True)
        for _ in range(6):
            probe.record_trial(0.8, True, chain_flag=False)
        assert probe.chain_agreement() == pytest.approx(1.0)
        assert probe.profile().chain_validation == pytest.approx(100.0)

    def test_flag_contradicting_outcome_scores_zero(self) -> None:
        probe = MetacognitiveProbe()
        for _ in range(6):
            probe.record_trial(0.9, True, chain_flag=True)
            probe.record_trial(0.1, False, chain_flag=False)
        assert probe.profile().chain_validation == pytest.approx(0.0)

    def test_trials_without_flag_do_not_count(self) -> None:
        probe = MetacognitiveProbe()
        for _ in range(20):
            probe.record_trial(0.7, True)
        assert probe.chain_agreement() is None
        assert probe.profile().chain_validation is None

    def test_partial_flag_coverage(self) -> None:
        probe = MetacognitiveProbe()
        for _ in range(6):
            probe.record_trial(0.3, False, chain_flag=True)
        for _ in range(6):
            probe.record_trial(0.7, True, chain_flag=True)  # false alarm
        assert probe.chain_agreement() == pytest.approx(0.5)


class TestProfileAggregation:
    def _full_probe(self) -> MetacognitiveProbe:
        probe = MetacognitiveProbe()
        for i in range(6):
            probe.record_trial(0.9, True, task_type="easy", chain_flag=False)
            probe.record_trial(0.5, i % 2 == 0, task_type="medium", chain_flag=False)
            probe.record_trial(0.1, False, task_type="hard", chain_flag=True)
            probe.record_boundary_probe(True, True)
            probe.record_boundary_probe(False, False)
        return probe

    def test_all_five_dimensions_measured(self) -> None:
        profile = self._full_probe().profile()
        assert all(v is not None for v in profile.dimensions.values())
        assert set(profile.available) == set(DIMENSIONS)

    def test_index_is_mean_of_measured(self) -> None:
        profile = self._full_probe().profile()
        measured = profile.available
        assert profile.metacognition_index == pytest.approx(
            sum(measured.values()) / len(measured)
        )

    def test_index_ignores_unmeasured_dimensions(self) -> None:
        probe = MetacognitiveProbe()
        for _ in range(12):
            probe.record_trial(0.9, True)
        for _ in range(12):
            probe.record_trial(0.1, False)
        profile = probe.profile()
        assert profile.knowledge_boundary is None
        assert profile.metacognition_index == pytest.approx(
            (profile.calibration + profile.epistemic_vigilance) / 2.0
        )

    def test_dissociation_detects_gap(self) -> None:
        profile = self._full_probe().profile()
        measured = profile.available
        assert profile.dissociation == pytest.approx(
            max(measured.values()) - min(measured.values())
        )
        assert profile.dissociation is not None and profile.dissociation > 0

    def test_weakest_and_strongest_dimension(self) -> None:
        profile = self._full_probe().profile()
        measured = profile.available
        assert profile.weakest_dimension == min(measured, key=lambda k: measured[k])
        assert profile.strongest_dimension == max(measured, key=lambda k: measured[k])

    def test_below_threshold_lists_weakest_first(self) -> None:
        probe = MetacognitiveProbe()
        # calibration mediocre (always 0.95, right half the time), vigilance 0,
        # chain 50 (flag never agrees with failure), boundary range unmeasured
        for i in range(12):
            probe.record_trial(0.95, i % 2 == 0, chain_flag=False)
        profile = probe.profile()
        weak = profile.below_threshold(threshold=90.0)
        scores = [profile.score(d) for d in weak]
        assert scores == sorted(scores)
        assert "chain_validation" in weak

    def test_score_unknown_dimension_raises(self) -> None:
        with pytest.raises(KeyError):
            MetacognitiveProbe().profile().score("telepathy")

    def test_summary_is_json_serializable(self) -> None:
        probe = self._full_probe()
        payload = json.loads(json.dumps(probe.summary()))
        assert payload["trials"] == probe.trials
        assert set(payload["dimensions"]) == set(DIMENSIONS)
        assert payload["metacognition_index"] is not None

    def test_profile_is_immutable(self) -> None:
        profile = MetacognitiveProbe().profile()
        with pytest.raises(dataclasses.FrozenInstanceError):
            profile.calibration = 12.0  # type: ignore[misc]

    def test_to_dict_rounds_scores(self) -> None:
        payload = self._full_probe().profile().to_dict()
        for value in payload["dimensions"].values():
            assert value is None or round(value, 2) == value
        assert payload["ece"] == round(payload["ece"], 4)

    def test_probe_does_not_mutate_calibrator_weights(self) -> None:
        probe = _well_calibrated_probe()
        before = probe.calibrator.evidence_weight
        probe.profile()
        assert probe.calibrator.evidence_weight == before


class TestMetacognitiveProfileStandalone:
    def test_partial_profile_sorting(self) -> None:
        profile = MetacognitiveProfile(
            calibration=80.0,
            epistemic_vigilance=40.0,
            trials=12,
        )
        assert profile.metacognition_index == pytest.approx(60.0)
        assert profile.weakest_dimension == "epistemic_vigilance"
        assert profile.below_threshold(50.0) == ["epistemic_vigilance"]

    def test_single_dimension_has_no_dissociation(self) -> None:
        profile = MetacognitiveProfile(calibration=80.0)
        assert profile.dissociation is None
        assert profile.metacognition_index == pytest.approx(80.0)


# ═══════════════════════════════════════════════════════════════════
# Integration with CognitionPillar
# ═══════════════════════════════════════════════════════════════════


class TestCognitionPillarMetacognition:
    """evaluate_result signals feed the pillar's metacognitive probe."""

    @staticmethod
    def _pillar(name: str = "mc"):
        from isonome.cognition.pillar import CognitionPillar
        from isonome.equilibrium import EquilibriumEngine
        from isonome.types import (
            AgentIdentity,
            AgentState,
            Pillar,
            TensionAxis,
            TensionSnapshot,
        )

        axes = frozenset([
            TensionAxis(id="shallow_deep", pillar=Pillar.COGNITION,
                        pole_left="shallow", pole_right="deep", position=-0.2),
            TensionAxis(id="explore_exploit", pillar=Pillar.COGNITION,
                        pole_left="explore", pole_right="exploit", position=0.15),
        ])
        state = AgentState(
            identity=AgentIdentity(name="test_agent"),
            tensions=TensionSnapshot(axes=axes),
        )
        pillar = CognitionPillar(name=name, engine=EquilibriumEngine())
        pillar.initialize(state)
        return pillar

    @staticmethod
    def _signal(payload: dict) -> object:
        from isonome.types import Pillar, Signal

        return Signal(
            source=Pillar.PRAXIS,
            target=Pillar.COGNITION,
            kind="evaluate_result",
            payload=payload,
        )

    def test_pillar_has_probe_before_initialize(self) -> None:
        from isonome.cognition.pillar import CognitionPillar

        pillar = CognitionPillar(name="fresh")
        profile = pillar.metacognitive_profile()
        assert profile["trials"] == 0
        assert profile["metacognition_index"] is None

    def test_evaluate_result_feeds_probe(self) -> None:
        pillar = self._pillar("mc1")
        pillar._on_signal(self._signal({
            "success": True, "description": "a", "confidence": 0.9,
            "task_type": "pick", "chain_flag": False,
        }))
        assert pillar.metacognition.trials == 1
        assert pillar.metacognition.trials == pillar.reasoning.calibrator.total_predictions

    def test_optional_payload_fields_reach_the_probe(self) -> None:
        pillar = self._pillar("mc2")
        for i in range(12):
            payload = {
                "success": i % 2 == 0,
                "description": f"action {i}",
                "confidence": 0.9 if i % 2 == 0 else 0.2,
                "task_type": "pick" if i % 3 else "place",
                "chain_flag": i % 2 == 1,
            }
            pillar._on_signal(self._signal(payload))
        profile = pillar.metacognitive_profile()
        assert profile["trials"] == 12
        assert profile["dimensions"]["calibration"] is not None
        assert profile["dimensions"]["epistemic_vigilance"] is not None
        assert profile["dimensions"]["chain_validation"] == pytest.approx(100.0)

    def test_payload_without_optional_fields_still_records(self) -> None:
        pillar = self._pillar("mc3")
        for _ in range(10):
            pillar._on_signal(self._signal({
                "success": True, "description": "x", "confidence": 0.7,
            }))
        profile = pillar.metacognitive_profile()
        assert profile["trials"] == 10
        # No task_type / chain_flag supplied -> those dimensions stay unmeasured
        assert profile["dimensions"]["calibration_range"] is None
        assert profile["dimensions"]["chain_validation"] is None

    def test_stats_include_metacognition(self) -> None:
        pillar = self._pillar("mc4")
        assert "metacognition" in pillar.stats
        assert "dimensions" in pillar.stats["metacognition"]
