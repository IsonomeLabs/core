"""Tests pinning the measurements in ``examples/stale_cert_probe.py``.

Research direction 14 (who owns a cached certification once it is stale): the
probe builds the anytime-valid monitor the direction said had to exist first
(a mixture e-process over the claim's own outcome stream) and then measures
what each candidate owner — issuer (refresh), verifier (pin), reader (report) —
can actually do in the framework.  These tests pin:

* the claim: no age, no evidence count, no owner/pin field, 1 reader (a CLI
  refusal message), 0 loop modules touching the cache;
* the disagreement: 400 outcomes at 0.70 against a snapshot that still says
  0.994 certified, 0 bytes changed;
* the monitor: Ville-bound null calibration, the repeated-fixed-test trap it
  replaces, detection delay vs a 200-outcome window comparator, and the point
  claim (0.994) vs certifier contract (0.99) distinction;
* the owner: 2 put sites (issuer + CLI), 1 get site (CLI), no stored pin
  field, and — since DEP-070 — a read-path pin channel (`get(now=, max_age=)`,
  `age_s` in the payload, `--max-age` / `--allow-stale`) measured
  through the real CLI on a 24 h-backdated entry; no module importing both the
  cache and the calibrator.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from examples.stale_cert_probe import (
    ALPHA,
    P0_CLAIM,
    _log_e,
    claim_cell,
    disagreement_cell,
    monitor_cell,
    owner_cell,
)


def _e1(s: float, n: float, p0: float) -> float:
    """Scalar mixture e-value for one (successes, outcomes) point."""
    return float(np.asarray(_log_e(np.array([s]), np.array([n]), p0)).reshape(-1)[0])


@pytest.fixture(scope="module")
def claim() -> dict:
    return claim_cell()


@pytest.fixture(scope="module")
def disagreement() -> dict:
    return disagreement_cell()


@pytest.fixture(scope="module")
def monitor() -> dict:
    return monitor_cell()


@pytest.fixture(scope="module")
def owner() -> dict:
    return owner_cell()


class TestClaim:
    def test_manifest_carries_a_point_estimate_and_a_boolean(self, claim: dict) -> None:
        assert claim["manifest_keys"] == [
            "certified",
            "iterations",
            "success_rate",
            "task_type",
            "topology_hash",
            "vla_version",
        ]
        assert claim["claim_fields"] == {
            "certified": True,
            "success_rate": 0.994,
            "iterations": 2,
        }

    def test_the_claim_does_not_carry_its_own_evidence_count(self, claim: dict) -> None:
        assert claim["claim_carries_episodes"] is False
        assert claim["evidence_episodes"] == 1000
        assert claim["evidence_successes"] == 994
        assert "episodes" in claim["evidence_keys"]
        assert "threshold" in claim["evidence_keys"]

    def test_no_field_can_hold_an_owner_a_pin_or_an_expiry(self, claim: dict) -> None:
        assert claim["owner_field_matches"] == []
        assert claim["snapshot_has_age_field"] is False

    def test_one_reader_and_it_only_formats_the_uncertified_refusal(
        self, claim: dict
    ) -> None:
        assert claim["claim_readers"] == ["isonome/cli.py"]
        assert claim["claim_reader_count"] == 1

    def test_no_loop_module_imports_the_praxis_cache(self, claim: dict) -> None:
        assert claim["cache_importers"] == [
            "isonome/cli.py",
            "isonome/praxis/__init__.py",
            "isonome/praxis/calibration/pipeline.py",
        ]

    def test_the_calibrator_never_imports_the_cache(self, claim: dict) -> None:
        assert claim["calibrator_importers"] == [
            "isonome/cognition/__init__.py",
            "isonome/cognition/metacognition.py",
            "isonome/cognition/pillar.py",
        ]

    def test_the_created_at_wall_clock_exists_in_meta(self, claim: dict) -> None:
        assert claim["meta_created_at_present"] is True
        assert claim["snapshot_has_revision"] == 1
        assert claim["history_lines"] == 1


class TestDisagreement:
    def test_the_snapshot_does_not_move_when_the_stream_does(
        self, disagreement: dict
    ) -> None:
        assert disagreement["snapshot_success_rate_after"] == 0.994
        assert disagreement["snapshot_certified_after"] is True
        assert disagreement["snapshot_revision_after"] == 1
        assert disagreement["cache_bytes_changed"] is False

    def test_the_gap_is_the_whole_distance(self, disagreement: dict) -> None:
        assert disagreement["final_gap"] == pytest.approx(0.294)
        assert disagreement["final_window_accuracy"] == pytest.approx(0.70)
        assert disagreement["final_window_ece"] == pytest.approx(0.25)

    def test_the_window_is_the_evidence_and_it_caps_at_200(
        self, disagreement: dict
    ) -> None:
        assert disagreement["final_n_eff"] == 200
        row = disagreement["rows"]["400"]
        assert row["n_eff"] == 200
        assert row["overconfident"] is True
        assert row["window_bias"] == pytest.approx(0.25)
        # lifetime ECE has diluted the same stream by the extra 200 records
        assert row["lifetime_ece"] < row["window_ece"]

    def test_gap_is_measured_at_every_checkpoint(self, disagreement: dict) -> None:
        rows = disagreement["rows"]
        assert rows["10"]["gap"] == pytest.approx(0.294)
        assert rows["200"]["gap"] == pytest.approx(0.279)
        for row in rows.values():
            assert row["claim"] == 0.994


class TestMonitorConstruction:
    """The e-process itself, on a single outcome."""

    def test_the_mixture_starts_at_one(self) -> None:
        assert _e1(0.0, 0.0, P0_CLAIM) == pytest.approx(0.0)

    def test_each_alternative_has_unit_expectation_at_p0(self) -> None:
        # E[LR_1 | p = p0] = 1 for every fixed alternative q < p0
        for q in (0.4, 0.7, 0.93):
            lr_success = q / P0_CLAIM
            lr_failure = (1.0 - q) / (1.0 - P0_CLAIM)
            assert P0_CLAIM * lr_success + (
                1.0 - P0_CLAIM
            ) * lr_failure == pytest.approx(1.0)

    def test_it_is_a_supermartingale_above_p0(self) -> None:
        # for p > p0, E[LR_1 | p] < 1 — so the composite H0 "p >= p0" is valid
        q = 0.7
        for p in (P0_CLAIM + 0.003, 0.999, 1.0):
            expectation = p * (q / P0_CLAIM) + (1.0 - p) * (
                (1.0 - q) / (1.0 - P0_CLAIM)
            )
            assert expectation <= 1.0 + 1e-12

    def test_all_successes_shrink_the_evidence(self) -> None:
        assert _e1(50.0, 50.0, P0_CLAIM) < -1.0

    def test_all_failures_raise_it_above_the_threshold(self) -> None:
        log_e = _e1(0.0, 10.0, P0_CLAIM)
        assert log_e > math.log(1.0 / ALPHA)


class TestMonitorCalibration:
    def test_null_false_alarm_is_inside_ville_bound(self, monitor: dict) -> None:
        assert monitor["alpha"] == ALPHA
        assert monitor["threshold_e"] == 20.0
        assert monitor["null_claim"]["ever_alarm_rate"] <= ALPHA
        assert monitor["null_contract"]["ever_alarm_rate"] <= ALPHA
        assert monitor["null_claim"]["runs"] == 1000
        assert monitor["null_claim"]["horizon"] == 2000

    def test_the_repeated_fixed_test_is_the_trap(self, monitor: dict) -> None:
        fixed = monitor["repeated_fixed_test"]
        # re-running a 5% z-test after every outcome fires ever for ~40% of
        # stable streams within 2000 outcomes, against <= 5% for the e-process
        assert fixed["ever_alarm_rate"] > 0.30
        assert fixed["ever_alarm_rate"] > 10 * monitor["null_claim"]["ever_alarm_rate"]
        assert fixed["single_final_test_rate"] < 0.12

    def test_delay_is_monotone_in_the_drift_magnitude(self, monitor: dict) -> None:
        delays = monitor["delay_claim_p0"]
        order = ["0.97", "0.95", "0.90", "0.85", "0.70"]
        medians = [delays[k]["e_median"] for k in order]
        assert medians == sorted(medians, reverse=True)
        assert all(delays[k]["e_alarm_rate"] == 1.0 for k in order)

    def test_e_process_detects_the_direction_12_drift_in_four_outcomes(
        self, monitor: dict
    ) -> None:
        assert monitor["delay_claim_p0"]["0.70"]["e_median"] <= 10
        assert monitor["delay_claim_p0"]["0.90"]["e_median"] <= 40
        assert monitor["delay_claim_p0"]["0.95"]["e_median"] <= 150
        assert monitor["delay_claim_p0"]["0.97"]["e_median"] <= 400

    def test_the_window_comparator_cannot_be_faster_than_its_window(
        self, monitor: dict
    ) -> None:
        delays = monitor["delay_claim_p0"]
        assert delays["0.70"]["window_median"] == 200
        assert delays["0.90"]["window_median"] == 200
        assert delays["0.95"]["window_median"] == 267
        # and it misses mild drift: no fixed gap threshold that catches 0.95 has
        # a window yet at 200, and the 0.97 threshold misses 37% of streams
        assert delays["0.97"]["window_alarm_rate"] < 1.0

    def test_the_contract_test_is_stricter_and_hence_slower(
        self, monitor: dict
    ) -> None:
        claim = monitor["delay_claim_p0"]
        contract = monitor["delay_contract_p0"]
        for k in ("0.97", "0.95", "0.90", "0.85", "0.70"):
            assert contract[k]["e_median"] >= claim[k]["e_median"]
        assert contract["0.97"]["e_median"] >= 2 * claim["0.97"]["e_median"]

    def test_the_direction_12_stream_is_overwhelming_evidence(
        self, monitor: dict
    ) -> None:
        for k in ("drift_0.70_at_400_claim", "drift_0.70_at_400_contract"):
            assert monitor[k]["alarmed"] is True
            assert monitor[k]["log10_e"] > 50.0
        for k in ("drift_0.95_at_400_claim", "drift_0.95_at_400_contract"):
            assert monitor[k]["alarmed"] is True
            assert monitor[k]["log10_e"] > 1.0


class TestOwner:
    def test_only_the_issuer_and_the_cli_can_write(self, owner: dict) -> None:
        refresh = owner["refresh"]
        assert refresh["put_call_sites"] == [
            "isonome/cli.py:686",
            "isonome/praxis/calibration/pipeline.py:391",
        ]
        assert refresh["put_call_site_count"] == 2
        assert refresh["loop_modules_with_cache_access"] == []

    def test_refresh_is_an_operator_command(self, owner: dict) -> None:
        refresh = owner["refresh"]
        assert refresh["operator_command_present"] is True
        assert set(refresh["cli_commands"]) == {
            "calibrate",
            "deploy",
            "init",
            "list",
            "lookup",
            "put",
            "run",
            "sim",
        }

    def test_refresh_costs_one_pipeline_run(self, owner: dict) -> None:
        refresh = owner["refresh"]
        assert refresh["wrote_to_cache"] is True
        assert refresh["certified"] is True
        assert refresh["refresh_cost_s"] > 0.05
        assert refresh["refresh_cost_s"] < 30.0

    def test_no_stored_pin_field_and_the_read_path_takes_a_clock(
        self, owner: dict
    ) -> None:
        pin = owner["pin"]
        # DEP-070: the clock is a read-time argument, not a stored field
        assert pin["get_signature"] == [
            "self",
            "key",
            "namespace",
            "revision",
            "now",
            "max_age",
        ]
        assert pin["get_accepts_now_or_max_age"] is True
        assert pin["owner_field_matches"] == []
        assert pin["snapshot_fields_that_could_hold_a_pin"] == []

    def test_the_lookup_has_age_stale_and_json_flags(self, owner: dict) -> None:
        pin = owner["pin"]
        assert pin["lookup_options"] == [
            "--namespace",
            "--revision",
            "--include-uncertified",
            "--max-age",
            "--allow-stale",
            "--near-match/--no-near-match",
            "--epsilon",
            "--cache-root",
        ]
        assert pin["lookup_has_max_age"] is True
        assert pin["lookup_has_allow_stale"] is True
        # the machine-readable channel (--json) is DEP-053, not this item
        assert pin["lookup_has_json_flag"] is False

    def test_the_report_has_evidence_and_age_but_not_created_at(
        self, owner: dict
    ) -> None:
        report = owner["report"]
        assert report["get_call_sites"] == ["isonome/cli.py:585"]
        assert report["payload_has_evidence"] is True
        assert report["payload_has_age"] is True
        assert report["payload_has_created_at"] is False
        assert report["meta_has_created_at"] is True
        assert "stale under --max-age" in report["cli_refusal_condition"]

    def test_the_pin_channel_refuses_24h_and_allows_the_override(
        self, owner: dict
    ) -> None:
        pc = owner["pin_channel"]
        assert pc["age_24h_s"] == 86400.0
        # fresh under a bound: passes, payload carries age_s and stale
        assert pc["fresh_max_age_rc"] == 0
        assert pc["fresh_exact_match"] is True
        assert pc["fresh_stale"] is False
        assert pc["payload_has_age_s"] is True
        assert pc["payload_has_stale"] is True
        # 24 h past created_at under --max-age 3600: refused, message names both
        assert pc["stale_max_age_rc"] == 4
        assert pc["stale_refusal_is_error_line"] is True
        assert pc["stale_refusal_names_revision"] is True
        assert pc["stale_refusal_names_age"] is True
        assert pc["stale_refusal_names_bound"] is True
        assert pc["stale_refusal_suggests_override"] is True
        # the override reads it, and says it is stale
        assert pc["allow_stale_rc"] == 0
        assert pc["allow_stale_exact_match"] is True
        assert pc["allow_stale_stale_flag"] is True
        # no bound: the pre-DEP-070 read path verbatim
        assert pc["unbounded_rc"] == 0
        assert pc["unbounded_stale_flag"] is False
        # the in-process predicate agrees with the CLI
        assert pc["entry_age_s"] == 86400.0
        assert pc["entry_age_reason"] == "max_age_exceeded"
        assert pc["get_refuses_stale"] is True
        assert pc["get_passes_fresh"] is True
        assert pc["is_stale_24h"] is True
        assert pc["is_stale_unbounded"] is False

    def test_no_module_holds_both_the_cache_and_the_calibrator(
        self, owner: dict
    ) -> None:
        assert owner["joint"]["modules_importing_both_count"] == 0
        assert owner["joint"]["modules_importing_both_cache_and_calibrator"] == []
