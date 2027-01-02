"""Tests pinning the measurements in ``examples/cache_coherence_probe.py``.

Research direction 12 (cache coherence between the calibration caches and the
live ``ConfidenceCalibrator``).  Each test pins one number the probe measured
about three calibration caches, one live calibrator, and the (absent) link
between them.
"""

from __future__ import annotations

import pytest

from examples.cache_coherence_probe import (
    certified_cell,
    feed_cell,
    identity_cell,
    pipeline_cell,
    readers_cell,
    restart_cell,
    surface_cell,
    ttl_cell,
    ttl_clock_cell,
)


@pytest.fixture(scope="module")
def surface() -> dict:
    return surface_cell()


@pytest.fixture(scope="module")
def feed() -> dict:
    return feed_cell()


@pytest.fixture(scope="module")
def certified() -> dict:
    return certified_cell()


@pytest.fixture(scope="module")
def ttl() -> dict:
    return ttl_cell()


@pytest.fixture(scope="module")
def restart() -> dict:
    return restart_cell()


@pytest.fixture(scope="module")
def readers() -> dict:
    return readers_cell()


@pytest.fixture(scope="module")
def identity() -> dict:
    return identity_cell()


@pytest.fixture(scope="module")
def ttl_clock() -> dict:
    return ttl_clock_cell()


@pytest.fixture(scope="module")
def pipeline() -> dict:
    return pipeline_cell()


# ── A: the surface ───────────────────────────────────────────────────────────


class TestSurface:
    def test_three_cache_classes(self, surface: dict) -> None:
        assert surface["cache_classes"] == [
            "core.CalibrationCache",
            "praxis.CalibrationCache",
            "core.UnifiedCalibrationCache",
        ]

    def test_unified_cache_is_never_instantiated_by_production_code(
        self, surface: dict
    ) -> None:
        assert surface["unified_instantiations_outside_tests"] == []

    def test_only_the_praxis_cache_is_wired_into_production(
        self, surface: dict
    ) -> None:
        assert surface["importers"]["praxis.CalibrationCache"] == [
            "isonome/cli.py",
            "isonome/praxis/__init__.py",
            "isonome/praxis/calibration/pipeline.py",
        ]
        assert surface["importers"]["core.CalibrationCache"] == [
            "isonome/core/__init__.py"
        ]

    def test_only_two_write_sites_and_one_read_site(self, surface: dict) -> None:
        assert surface["cache_put_sites"] == [
            "isonome/cli.py::cache_put",
            "isonome/praxis/calibration/pipeline.py::run",
        ]
        assert surface["cache_get_sites"] == ["isonome/cli.py::cache_lookup"]

    def test_no_call_passes_a_calibrator_into_a_cache(self, surface: dict) -> None:
        assert surface["calls_passing_a_calibrator_into_a_cache"] == []

    def test_calibrator_has_no_cache_attribute(self, surface: dict) -> None:
        assert surface["calibrator_has_any_cache_attribute"] is False


# ── B: feed the calibrator, watch the cache ──────────────────────────────────


class TestFeed:
    def test_cache_bytes_do_not_move_after_400_outcomes(self, feed: dict) -> None:
        # meta.json + package.json + history.jsonl (one put, DEP-058)
        assert feed["cache_files"] == 3
        assert feed["cache_bytes_unchanged_after_400_outcomes"] is True

    def test_calibrator_did_see_the_outcomes(self, feed: dict) -> None:
        assert feed["calibrator_total_predictions"] == 400
        assert feed["calibrator_ece_after"] == 0.25
        assert feed["calibrator_bias_after"] == 0.25

    def test_cached_snapshot_still_claims_0_994(self, feed: dict) -> None:
        assert feed["cached_manifest_success_rate"] == 0.994
        assert feed["cached_manifest_certified"] is True

    def test_the_gap_between_snapshot_and_live_accuracy(self, feed: dict) -> None:
        assert feed["cached_vs_measured_gap"] == 0.294

    def test_cache_entry_has_no_calibrator_provenance(self, feed: dict) -> None:
        assert feed["cache_entry_mentions_a_calibrator"] is False


# ── C: three definitions of "certified" ──────────────────────────────────────


class TestCertified:
    def test_praxis_package_has_no_top_level_certified_field(
        self, certified: dict
    ) -> None:
        assert certified["praxis_has_certified_field"] is False
        assert "manifest" in certified["praxis_fields"]

    def test_praxis_cache_stores_an_uncertified_package(self, certified: dict) -> None:
        assert certified["praxis_stores_uncertified_package"] is True

    def test_core_cache_has_an_explicit_flag_and_a_filter(
        self, certified: dict
    ) -> None:
        assert certified["core_explicit_flag_round_trips"] is True
        assert certified["core_certified_only_filters_uncertified"] is True

    def test_unified_rejects_a_praxis_package_by_type(self, certified: dict) -> None:
        assert certified["unified_accepts_praxis_package"] is False
        assert "is_expired" in certified["unified_praxis_package_error"]
        assert certified["unified_praxis_package_error"].startswith("AttributeError")

    def test_unified_inference_misses_the_pipeline_shape(self, certified: dict) -> None:
        assert certified["pipeline_sim_metrics_top_level_keys"] == [
            "lighting",
            "validation",
        ]
        assert certified["unified_certified_for_pipeline_shaped_package"] is False
        assert certified["unified_certified_only_misses_pipeline_package"] is True

    def test_unified_inference_fires_on_a_flat_success_rate(
        self, certified: dict
    ) -> None:
        assert (
            certified["unified_inference_key"] == 'sim_metrics["success_rate"] >= 0.99'
        )
        assert certified["unified_certified_for_flat_sim_metrics"] is True


# ── D: TTL ───────────────────────────────────────────────────────────────────


class TestTtl:
    def test_praxis_entry_has_no_ttl_field(self, ttl: dict) -> None:
        assert ttl["praxis_meta_keys"] == [
            "created_at",
            "key",
            "namespace",
            "revision",
            "topology_vector",
        ]
        assert ttl["praxis_has_ttl_field"] is False
        assert ttl["praxis_entry_survives_any_age"] is True

    def test_core_default_ttl_is_none_and_explicit_ttl_expires_on_read(
        self, ttl: dict
    ) -> None:
        assert ttl["core_default_ttl"] is None
        assert ttl["core_ttl_expiry_on_read"] is True

    def test_core_expiry_on_read_counts_an_eviction(self, ttl: dict) -> None:
        # DEP-059: the read that deletes an expired entry is an eviction, and
        # the entry is gone, so a following evict_expired finds nothing.
        assert ttl["core_evict_expired_after_get_read"] == 0
        assert ttl["core_stats_after_expiry"] == {
            "hits": 0,
            "misses": 1,
            "evictions": 1,
            "puts": 1,
        }

    def test_unified_expires_on_read(self, ttl: dict) -> None:
        assert ttl["unified_ttl_expiry_on_read"] is True

    def test_only_core_and_unified_carry_stats(self, ttl: dict) -> None:
        assert ttl["praxis_has_stats"] is False
        assert ttl["core_has_stats"] is True
        assert ttl["unified_has_stats"] is True


# ── E: restart ───────────────────────────────────────────────────────────────


class TestRestart:
    def test_cache_entry_survives_restart_without_a_snapshot(
        self, restart: dict
    ) -> None:
        assert restart["cache_entry_survives_restart_without_snapshot"] is True
        assert restart["cache_keys_after_restart"] == 1

    def test_calibrator_is_reset_to_a_cold_state(self, restart: dict) -> None:
        assert restart["calibrator_ece_before_restart"] == 0.25
        assert (
            restart["calibrator_total_predictions_after_restart_without_snapshot"] == 0
        )
        assert restart["calibrator_ece_after_restart_without_snapshot"] == 0.0

    def test_calibrator_snapshot_restores_the_window_and_ece(
        self, restart: dict
    ) -> None:
        assert restart["calibrator_total_predictions_after_from_dict"] == 200
        assert restart["snapshot_restores_identical_ece"] is True
        assert restart["snapshot_restores_prediction_window"] is True

    def test_snapshot_carries_bins_predictions_and_weights(self, restart: dict) -> None:
        assert restart["calibrator_snapshot_keys"] == [
            "bins",
            "child_weight",
            "drift_threshold",
            "ece_history",
            "evidence_weight",
            "num_bins",
            "predictions",
            "total_adjustments",
            "total_predictions",
            "window_size",
        ]


# ── F: readers ───────────────────────────────────────────────────────────────


class TestReaders:
    def test_no_agent_or_pillar_module_touches_a_cache(self, readers: dict) -> None:
        assert readers["agent_or_pillar_modules_referencing_a_cache"] == []
        assert readers["equilibrium_modules_referencing_a_cache"] == []

    def test_praxis_lookup_has_no_certified_filter(self, readers: dict) -> None:
        assert readers["praxis_lookup_returns_uncertified_package"] is True


# ── G: one digest, three classes; overwrite in place ─────────────────────────


class TestIdentity:
    def test_all_three_key_classes_agree_on_the_digest(self, identity: dict) -> None:
        assert identity["key_digests_equal"] is True
        assert identity["digest_sample"] == "c6f90c282cd86e6d"

    def test_an_entry_directory_carries_a_revision_slot_and_a_history(self, identity: dict) -> None:
        # DEP-058: the live entry is meta+package plus the append-only history;
        # a second put archives the first under revisions/1/.
        assert identity["praxis_entry_files"] == [
            "history.jsonl",
            "meta.json",
            "package.json",
        ]
        assert identity["praxis_entry_files_after_overwrite"] == [
            "history.jsonl",
            "meta.json",
            "package.json",
            "revisions",
        ]

    def test_re_putting_keeps_the_previous_revision_readable_by_number(
        self, identity: dict
    ) -> None:
        assert identity["revisions_after_overwrite"] == [1, 2]
        assert identity["revision_1_success_rate"] == 0.994
        assert identity["revision_1_certified"] is True

    def test_every_put_is_one_line_of_history(self, identity: dict) -> None:
        assert identity["history_revisions"] == [1, 2]
        assert identity["history_certified"] == [True, False]
        assert identity["history_sources"] == ["put", "put"]

    def test_the_latest_slot_holds_the_uncertified_package(self, identity: dict) -> None:
        assert identity["overwrite_leaves_previous_version"] == 0.994
        assert (
            identity["certified_then_uncertified_same_key_returns_certified"] is False
        )
        assert (
            identity["certified_then_uncertified_same_key_returns_success_rate"] == 0.62
        )

    def test_core_cache_defaults_to_unbounded(self, identity: dict) -> None:
        assert identity["core_default_max_size_unbounded"] is True


# ── H: the TTL clock is a persisted wall clock ──────────────────────────────


class TestTtlClock:
    def test_entry_json_carries_a_wall_clock_stamp_and_no_monotonic_one(
        self, ttl_clock: dict
    ) -> None:
        assert ttl_clock["unified_entry_json_carries_wall_clock_measured_at"] is True
        assert ttl_clock["stored_cached_at_key"] == "measured_at"
        assert ttl_clock["monotonic_cached_at_serialized"] is False
        assert "cached_at" not in ttl_clock["stored_entry_keys"]

    def test_same_boot_expiry_works(self, ttl_clock: dict) -> None:
        assert ttl_clock["same_boot_expiry_on_read"] is True

    def test_reboot_aged_entry_is_refused(self, ttl_clock: dict) -> None:
        assert ttl_clock["reboot_entry_loaded"] is False
        assert ttl_clock["reboot_entry_treated_as_fresh"] is False
        assert ttl_clock["reboot_reported_age_s"] is None

    def test_legacy_monotonic_stamp_is_refused(self, ttl_clock: dict) -> None:
        assert ttl_clock["legacy_monotonic_stamp_refused"] is True

    def test_clock_is_injectable(self, ttl_clock: dict) -> None:
        assert ttl_clock["injectable_clock_hit_at_next_minute"] is True
        assert ttl_clock["injectable_clock_miss_past_ttl"] is True

    def test_core_round_trips_the_wall_stamp(self, ttl_clock: dict) -> None:
        assert ttl_clock["core_restored_measured_at_equals_original"] is True
        assert ttl_clock["core_future_monotonic_never_expires"] is True

    def test_expired_read_is_counted_as_an_eviction(self, ttl_clock: dict) -> None:
        assert ttl_clock["core_expired_get_returns"] is True
        after = ttl_clock["core_stats_after_expired_get"]
        before = ttl_clock["core_stats_before_expired_get"]
        assert after["misses"] == before["misses"] + 1
        assert after["evictions"] == before["evictions"] + 1

    def test_calibrator_keeps_all_time_bins_and_a_200_window(
        self, ttl_clock: dict
    ) -> None:
        assert ttl_clock["calibrator_window_len"] == 200
        assert ttl_clock["calibrator_bin_total_after_255"] == 255
        assert ttl_clock["calibrator_ece_all_time_bins"] == 0.030392


# ── I: the pipeline write path ───────────────────────────────────────────────


class TestPipeline:
    def test_pipeline_caches_a_certified_package(self, pipeline: dict) -> None:
        assert pipeline["certified_run_certified"] is True
        assert pipeline["certified_run_manifest_certified"] is True

    def test_the_artifact_sim_metrics_are_nested(self, pipeline: dict) -> None:
        assert pipeline["certified_run_sim_metrics_top_level_keys"] == [
            "lighting",
            "validation",
        ]

    def test_pipeline_does_not_cache_an_uncertified_package(self, pipeline: dict) -> None:
        # DEP-058: the write is gated -- an uncertified run is exported but
        # never takes the cache slot, and nothing is appended to its history.
        assert pipeline["uncertified_run_certified"] is False
        assert pipeline["uncertified_run_still_cached"] is False
        assert pipeline["uncertified_run_manifest_certified"] is None
        assert pipeline["uncertified_run_cache_entry_dir"] is None
        assert pipeline["uncertified_run_history"] == []

    def test_the_certified_write_is_one_source_labelled_revision(
        self, pipeline: dict
    ) -> None:
        assert pipeline["certified_run_revisions"] == [1]
        assert pipeline["certified_run_history"] == [
            {"revision": 1, "certified": True, "source": "calibration_pipeline"}
        ]

    def test_unified_cache_classifies_the_pipeline_artifact_uncertified(
        self, pipeline: dict
    ) -> None:
        assert pipeline["unified_certified_for_pipeline_artifact"] is False
        assert pipeline["unified_certified_only_returns_pipeline_artifact"] is False

    def test_praxis_package_into_the_unified_cache_raises(self, pipeline: dict) -> None:
        assert pipeline["praxis_package_into_unified_cache_error"].startswith(
            "AttributeError"
        )
        assert "is_expired" in pipeline["praxis_package_into_unified_cache_error"]

    def test_the_mock_validator_certifies_at_zero_success_when_threshold_is_zero(
        self, pipeline: dict
    ) -> None:
        assert pipeline["certified_run_validation_success_rate"] == 0.0
