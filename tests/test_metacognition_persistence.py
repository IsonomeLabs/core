"""Tests for metacognitive persistence and the weak-dimension magnitude channel (iter-036).

Two gaps were flagged independently by the dashboard and research consumers of
iteration-035:

  1. ``MetacognitiveProfile.below_threshold()`` returned names only, so a gate
     could not tell a dimension at 5/100 from one at 45/100.
  2. Neither the profile nor the probe could be serialized, so after a restart
     a delegation gate was UNCALIBRATED until 10 new trials arrived.

Covers:
  - MetacognitiveProfile.weak_dimensions(): (name, score) magnitudes, ordering,
    threshold, consistency with below_threshold()
  - MetacognitiveProfile.from_dict(): nested + flat payloads, None stays None,
    missing keys → defaults
  - MetacognitiveProbe.to_dict()/from_dict(): lossless round-trip, no
    double-counting in the embedded calibrator, calibrator rebuild from trials
    when the calibrator payload is missing, malformed entries skipped,
    JSON-serializable
"""

import json

from isonome.cognition.metacognition import (
    DIMENSIONS,
    MetacognitiveProbe,
    MetacognitiveProfile,
)

# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════


def populated_probe(n: int = 40) -> MetacognitiveProbe:
    """A probe with enough data for all five dimensions."""
    probe = MetacognitiveProbe()
    # confidence tracks correctness loosely, so vigilance > 0
    for i in range(n):
        correct = i % 3 != 0
        conf = 0.85 if correct else 0.45
        probe.record_trial(
            conf,
            correct,
            task_type=("easy", "hard", "medium")[i // 4 % 3],
            chain_flag=(not correct) if i % 2 == 0 else None,
        )
    for i in range(14):
        known = i % 2 == 0
        probe.record_boundary_probe(self_reported_known=known, correct=known)
    return probe


# ═══════════════════════════════════════════════════════════════════
# Magnitude channel on the profile
# ═══════════════════════════════════════════════════════════════════


class TestWeakDimensionMagnitudes:
    def test_weak_dimensions_returns_pairs_weakest_first(self):
        profile = MetacognitiveProfile(
            calibration=90.0,
            epistemic_vigilance=5.0,
            knowledge_boundary=30.0,
            calibration_range=80.0,
            chain_validation=45.0,
        )
        assert profile.weak_dimensions() == [
            ("epistemic_vigilance", 5.0),
            ("knowledge_boundary", 30.0),
            ("chain_validation", 45.0),
        ]

    def test_below_threshold_still_returns_names_in_same_order(self):
        profile = MetacognitiveProfile(
            calibration=90.0,
            epistemic_vigilance=5.0,
            knowledge_boundary=30.0,
            chain_validation=45.0,
        )
        names = profile.below_threshold()
        assert names == ["epistemic_vigilance", "knowledge_boundary", "chain_validation"]
        assert names == [k for k, _ in profile.weak_dimensions()]

    def test_threshold_argument_filters(self):
        profile = MetacognitiveProfile(epistemic_vigilance=20.0, chain_validation=45.0)
        assert profile.weak_dimensions(threshold=30.0) == [("epistemic_vigilance", 20.0)]

    def test_unmeasured_dimensions_excluded(self):
        profile = MetacognitiveProfile(epistemic_vigilance=10.0)
        assert profile.weak_dimensions() == [("epistemic_vigilance", 10.0)]

    def test_no_weak_dimensions_is_empty(self):
        profile = MetacognitiveProfile(epistemic_vigilance=80.0)
        assert profile.weak_dimensions() == []

    def test_to_dict_includes_weak_dimension_scores(self):
        profile = MetacognitiveProfile(
            calibration=90.0, epistemic_vigilance=5.0, knowledge_boundary=30.0
        )
        data = profile.to_dict()
        assert data["weak_dimension_scores"] == [
            ["epistemic_vigilance", 5.0],
            ["knowledge_boundary", 30.0],
        ]


# ═══════════════════════════════════════════════════════════════════
# Profile deserialization
# ═══════════════════════════════════════════════════════════════════


class TestProfileFromDict:
    def test_roundtrip_from_to_dict(self):
        probe = populated_probe()
        profile = probe.profile()
        restored = MetacognitiveProfile.from_dict(profile.to_dict())

        assert set(restored.available) == set(profile.available)
        for dim in profile.available:
            # to_dict rounds dimensions to 2 decimals
            assert restored.score(dim) == round(profile.score(dim), 2)
        assert restored.trials == profile.trials
        assert restored.boundary_probes == profile.boundary_probes
        assert restored.meta_auc == round(profile.meta_auc, 4)
        assert restored.weak_dimensions() == [
            (k, round(v, 2)) for k, v in profile.weak_dimensions()
        ]

    def test_flat_payload_accepted(self):
        restored = MetacognitiveProfile.from_dict(
            {
                "calibration": 88.0,
                "epistemic_vigilance": 12.0,
                "trials": 25,
                "boundary_probes": 11,
                "ece": 0.04,
            }
        )
        assert restored.calibration == 88.0
        assert restored.epistemic_vigilance == 12.0
        assert restored.knowledge_boundary is None
        assert restored.trials == 25
        assert restored.boundary_probes == 11
        assert restored.ece == 0.04

    def test_absent_dimension_stays_none_not_zero(self):
        restored = MetacognitiveProfile.from_dict({"dimensions": {"calibration": 70.0}})
        assert restored.calibration == 70.0
        for dim in DIMENSIONS:
            if dim != "calibration":
                assert restored.score(dim) is None

    def test_empty_payload_gives_unmeasured_profile(self):
        restored = MetacognitiveProfile.from_dict({})
        assert restored.available == {}
        assert restored.metacognition_index is None
        assert restored.trials == 0
        assert restored.ece == 0.0

    def test_tolerates_none_values(self):
        restored = MetacognitiveProfile.from_dict(
            {
                "dimensions": {"calibration": None, "epistemic_vigilance": 30.0},
                "ece": None,
                "meta_auc": None,
                "range_rho": None,
            }
        )
        assert restored.calibration is None
        assert restored.epistemic_vigilance == 30.0
        assert restored.ece == 0.0


# ═══════════════════════════════════════════════════════════════════
# Probe persistence
# ═══════════════════════════════════════════════════════════════════


class TestProbePersistence:
    def test_roundtrip_preserves_profile_exactly(self):
        probe = populated_probe()
        before = probe.profile()
        data = json.loads(json.dumps(probe.to_dict()))  # must be JSON-safe
        restored = MetacognitiveProbe.from_dict(data)
        after = restored.profile()

        for dim in DIMENSIONS:
            assert after.score(dim) == before.score(dim), dim
        assert after.trials == before.trials
        assert after.boundary_probes == before.boundary_probes
        assert after.ece == before.ece
        assert after.meta_auc == before.meta_auc
        assert after.metacognition_index == before.metacognition_index

    def test_restored_probe_is_warm_immediately(self):
        # The restart gap: a fresh probe reports nothing until MIN_SAMPLES.
        probe = populated_probe()
        assert MetacognitiveProbe().profile().available == {}
        restored = MetacognitiveProbe.from_dict(probe.to_dict())
        assert restored.profile().available != {}
        assert restored.trials == probe.trials

    def test_calibrator_not_double_counted(self):
        probe = populated_probe()
        restored = MetacognitiveProbe.from_dict(probe.to_dict())
        assert (
            restored.calibrator.total_predictions
            == probe.calibrator.total_predictions
        )
        assert restored.profile().ece == probe.profile().ece

    def test_calibrator_rebuilt_from_trials_when_payload_missing(self):
        probe = populated_probe()
        data = probe.to_dict()
        data.pop("calibrator")
        restored = MetacognitiveProbe.from_dict(data)
        assert restored.calibrator.total_predictions == probe.trials
        assert restored.profile().ece == probe.profile().ece
        assert (
            restored.profile().calibration == probe.profile().calibration
        )

    def test_trial_fields_survive(self):
        probe = MetacognitiveProbe()
        probe.record_trial(0.9, True, task_type="easy", chain_flag=False)
        probe.record_trial(0.2, False, task_type="hard", chain_flag=True)
        restored = MetacognitiveProbe.from_dict(probe.to_dict())
        assert restored.trials == 2
        assert [t.task_type for t in restored._trials] == ["easy", "hard"]
        assert [t.chain_flag for t in restored._trials] == [False, True]

    def test_boundary_window_survives(self):
        probe = MetacognitiveProbe()
        for known, ok in [(True, True), (False, False), (True, False), (False, True)] * 3:
            probe.record_boundary_probe(known, ok)
        restored = MetacognitiveProbe.from_dict(probe.to_dict())
        assert restored.boundary_probes == probe.boundary_probes
        assert (
            restored.knowledge_boundary_accuracy()
            == probe.knowledge_boundary_accuracy()
        )

    def test_malformed_entries_are_skipped(self):
        data = {
            "trials": [
                {"confidence": 0.8, "correct": True},
                {"confidence": "not-a-number", "correct": True},
                {"correct": True},
                "garbage",
            ],
            "boundary": [[True, True], [True], "nope", [False, False]],
        }
        restored = MetacognitiveProbe.from_dict(data)
        assert restored.trials == 1
        assert restored.boundary_probes == 2

    def test_min_samples_and_window_preserved(self):
        probe = MetacognitiveProbe(window_size=25, min_samples=4)
        for i in range(5):
            probe.record_trial(0.6, i % 2 == 0)
        restored = MetacognitiveProbe.from_dict(probe.to_dict())
        assert restored.trials == 5
        assert restored._window == 25
        # min_samples=4 < 5 trials → calibration is measured
        assert restored.profile().calibration is not None
        assert MetacognitiveProbe().profile().calibration is None

    def test_empty_probe_roundtrip(self):
        restored = MetacognitiveProbe.from_dict(MetacognitiveProbe().to_dict())
        assert restored.trials == 0
        assert restored.profile().available == {}
