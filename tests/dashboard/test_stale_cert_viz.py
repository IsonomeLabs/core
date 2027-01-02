"""Tests for the CERTIFICATION · AGE IS NOT THE PREDICATE dashboard panel.

The panel is the static twin of ``examples/stale_cert_probe.py`` cells A–D
(direction 14 / DEP-069..071), re-derived: ``dashboard/stale_cert.py`` runs one
real ``CalibrationPipeline.run`` and reads back the manifest it wrote, re-measures
the mixture e-process (null ever-alarm rate, delay table at both nulls) against
a repeated fixed z-test, and re-reads the owner facts from source (put/get call
sites, signatures, CLI options, loop modules, cache+calibrator importers).

  DEP-069  no anytime-valid monitor in isonome/ and 0 modules import both the
           cache and the calibrator — the join does not exist   (still open)
  DEP-070  the pin channel: was "no now/max_age, no age in the payload, no
           field for an owner, no --max-age/--json" — CLOSED in iteration-073
           (get(now=, max_age=), age_s in the payload, --max-age /
           --allow-stale / --json, the refusal names the age and the revision;
           still no stored pin field)
  DEP-071  the claim carries no evidence: episodes/successes/threshold live in
           sim_metrics.validation, read only by the unwired unified cache
           (still open)

DEP-069 and DEP-071 remain open; DEP-070 is closed and the contract statement
that described it now states the read-path predicate (a regression re-opens the
flag and fails the statement).  The panel is the observation a fix is read
against.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.server import (
    _STALE_CERT_CACHE,
    _stale_cert_state,
    _stale_cert_state_for,
    extract_agent_state,
)
from dashboard.stale_cert import (
    ALPHA,
    P0_CLAIM,
    _contract,
    analyze,
)

_DASHBOARD_HTML = _PROJECT_ROOT / "dashboard" / "index.html"
_PROBE = _PROJECT_ROOT / "examples" / "stale_cert_probe.py"

_NODE_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");

const html = fs.readFileSync(process.argv[2], "utf8");
const payload = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const start = html.indexOf("<script>") + "<script>".length;
const end = html.lastIndexOf("</script>");
const code = html.slice(start, end);

const els = new Map();
function makeEl(id) {
  const el = {
    id: id, innerHTML: "", className: "", style: {}, children: [],
    classList: { add() {}, remove() {}, toggle() {} },
    appendChild() {}, addEventListener() {},
    querySelectorAll() { return []; }, querySelector() { return null; },
    getContext() { return null; },
    getBoundingClientRect() { return { width: 0, height: 0, top: 0, left: 0 }; },
    setAttribute() {}, removeAttribute() {},
  };
  let text = "";
  Object.defineProperty(el, "textContent", {
    get() { return text; },
    set(v) { text = String(v); el.innerHTML = text; },
  });
  return el;
}
function get(id) { if (!els.has(id)) els.set(id, makeEl(id)); return els.get(id); }
const document = {
  getElementById: get, querySelector: (s) => get(s), querySelectorAll: () => [],
  createElement: (tag) => makeEl("created:" + tag), addEventListener() {},
  body: get("body"), documentElement: get("html"),
};
const sandbox = {
  document: document, console: console, fetch: () => new Promise(() => {}),
  setInterval: () => 0, setTimeout: () => 0, clearInterval: () => {},
  requestAnimationFrame: () => 0, navigator: { userAgent: "" },
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;
sandbox.self = sandbox;
vm.createContext(sandbox);
vm.runInContext(code, sandbox, { filename: "dashboard-inline.js" });
if (typeof sandbox.renderStaleCert !== "function") {
  throw new Error("renderStaleCert is not defined in index.html");
}
sandbox.renderStaleCert(payload);
process.stdout.write(JSON.stringify({
  badge: get("sc-badge").textContent,
  badgeClass: get("sc-badge").className,
  claim: get("sc-claim").textContent,
  carries: get("sc-carries").textContent,
  evidence: get("sc-evidence").textContent,
  claimreaders: get("sc-claimreaders").textContent,
  evidreaders: get("sc-evidreaders").textContent,
  age: get("sc-age").textContent,
  ownerfields: get("sc-ownerfields").textContent,
  write: get("sc-write").textContent,
  monitor: get("sc-monitor").textContent,
  impl: get("sc-impl").textContent,
  nulls: get("sc-null").textContent,
  fixed: get("sc-fixed").textContent,
  delayk: get("sc-delayk").textContent,
  delayc: get("sc-delayc").textContent,
  window: get("sc-window").textContent,
  pin: get("sc-pin").textContent,
  pinch: get("sc-pinch").textContent,
  sites: get("sc-sites").textContent,
  joint: get("sc-joint").textContent,
  live: get("sc-live").textContent,
  contract: get("sc-contract").textContent,
  warning: get("sc-warning").textContent,
  warningDisplay: get("sc-warning").style.display,
  flags: get("sc-flags").innerHTML,
  tbody: get("sc-tbody").innerHTML,
  dbody: get("sc-dbody").innerHTML,
  ctbody: get("sc-contract-tbody").innerHTML,
  note: get("sc-note").textContent,
}));
"""


def _node_available() -> bool:
    import shutil

    return shutil.which("node") is not None


@pytest.fixture(scope="module")
def block() -> dict:
    return analyze(_PROJECT_ROOT)


@pytest.fixture(scope="module")
def probe_module():
    spec = importlib.util.spec_from_file_location("stale_cert_probe_for_viz", _PROBE)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def probe_cells(probe_module) -> dict:
    return {
        "claim": probe_module.claim_cell(),
        "monitor": probe_module.monitor_cell(),
        "owner": probe_module.owner_cell(),
    }


# ── measured behaviour vs the probe's own cells ───────────────────────


class TestMatchesProbeCells:
    def test_claim_readers_and_evidence_readers_match_cell_A(self, block, probe_cells):
        claim = block["static"]["claim"]
        cell = probe_cells["claim"]
        assert claim["claim_readers"] == cell["claim_readers"] == ["isonome/cli.py"]
        assert claim["evidence_readers"] == cell["evidence_readers"]
        assert claim["cache_importers"] == cell["cache_importers"]
        assert claim["calibrator_importers"] == cell["calibrator_importers"]
        assert claim["manifest_keys"] == cell["manifest_keys"]
        assert claim["evidence_location"] == cell["evidence_location"]

    def test_claim_structure_matches_cell_A(self, block, probe_cells):
        claim = block["static"]["claim"]
        cell = probe_cells["claim"]
        assert (
            claim["claim_carries_episodes"] == cell["claim_carries_episodes"] is False
        )
        assert claim["meta_keys"] == cell["meta_keys"]
        assert (
            claim["meta_created_at_present"] == cell["meta_created_at_present"] is True
        )
        assert (
            claim["snapshot_has_age_field"] == cell["snapshot_has_age_field"] is False
        )
        assert claim["owner_field_matches"] == cell["owner_field_matches"] == []
        assert claim["snapshot_has_revision"] == cell["snapshot_has_revision"] == 1

    def test_monitor_construction_matches_cell_C(self, block, probe_cells):
        mon = block["static"]["monitor"]
        cell = probe_cells["monitor"]
        assert mon["alpha"] == cell["alpha"] == ALPHA
        assert mon["threshold_e"] == cell["threshold_e"] == 20.0
        assert mon["alternative_grid"] == cell["alternative_grid"]
        assert mon["p0_claim"] == cell["p0_claim"] == P0_CLAIM
        assert mon["p0_contract"] == cell["p0_contract"] == 0.99

    def test_null_rates_match_cell_C(self, block, probe_cells):
        m = block["measured"]
        cell = probe_cells["monitor"]
        assert (
            m["null_claim"]["ever_alarm_rate"] == cell["null_claim"]["ever_alarm_rate"]
        )
        assert (
            m["null_contract"]["ever_alarm_rate"]
            == cell["null_contract"]["ever_alarm_rate"]
        )
        assert m["repeated_fixed_test"] == cell["repeated_fixed_test"]
        assert m["null_claim"]["runs"] == cell["null_claim"]["runs"] == 1000
        assert m["null_claim"]["horizon"] == cell["null_claim"]["horizon"] == 2000

    def test_delay_tables_match_cell_C(self, block, probe_cells):
        m = block["measured"]
        cell = probe_cells["monitor"]
        assert m["delay_claim_p0"] == cell["delay_claim_p0"]
        assert m["delay_contract_p0"] == cell["delay_contract_p0"]
        assert m["drift_0.70_at_400_claim"] == cell["drift_0.70_at_400_claim"]
        assert m["drift_0.70_at_400_contract"] == cell["drift_0.70_at_400_contract"]

    def test_owner_entry_points_match_cell_D(self, block, probe_cells):
        owner = block["static"]["owner"]
        cell = probe_cells["owner"]
        assert owner["refresh"]["put_call_sites"] == cell["refresh"]["put_call_sites"]
        assert (
            owner["refresh"]["put_call_site_count"]
            == cell["refresh"]["put_call_site_count"]
        )
        assert owner["report"]["get_call_sites"] == cell["report"]["get_call_sites"]
        assert owner["refresh"]["loop_modules_with_cache_access"] == []
        assert owner["refresh"]["cli_commands"] == cell["refresh"]["cli_commands"]

    def test_owner_pin_and_payload_match_cell_D(self, block, probe_cells):
        owner = block["static"]["owner"]
        cell = probe_cells["owner"]
        assert owner["pin"]["get_signature"] == cell["pin"]["get_signature"]
        assert owner["pin"]["put_signature"] == cell["pin"]["put_signature"]
        assert owner["pin"]["lookup_options"] == cell["pin"]["lookup_options"]
        assert owner["pin"]["get_accepts_now_or_max_age"] is True
        assert owner["pin"]["lookup_has_max_age"] is True
        assert owner["pin"]["lookup_has_allow_stale"] is True
        # --json is DEP-053's machine channel, not the pin channel
        assert owner["pin"]["lookup_has_json_flag"] is False
        assert owner["report"]["payload_has_age"] is True
        assert owner["report"]["payload_has_created_at"] is False
        assert owner["report"]["meta_has_created_at"] is True
        assert owner["joint"]["modules_importing_both_count"] == 0
        assert owner["pin_channel"] == cell["pin_channel"]

    def test_payload_keys_match_cell_D(self, block, probe_cells):
        owner = block["static"]["owner"]
        cell = probe_cells["owner"]
        assert set(owner["report"]["lookup_payload_keys"]) == set(
            cell["report"]["lookup_payload_keys"]
        )


# ── static facts ──────────────────────────────────────────────────────


class TestStaticFacts:
    def test_the_claim_comes_from_a_real_pipeline_run(self, block):
        claim = block["static"]["claim"]
        # the panel runs CalibrationPipeline.run: the manifest it reads back is
        # the one the write path produced (not a hand-shaped fixture)
        assert claim["config_episodes"] == 20
        assert claim["config_threshold"] == 0.0
        assert claim["write_s"] > 0
        assert claim["claim_fields"]["certified"] is True
        assert claim["claim_fields"]["iterations"] == 1

    def test_the_claim_carries_no_evidence(self, block):
        claim = block["static"]["claim"]
        assert claim["claim_carries_episodes"] is False
        assert claim["claim_carries_measured_at"] is False
        for absent in ("episodes", "successes", "threshold", "measured_at"):
            assert absent not in claim["manifest_keys"]

    def test_the_evidence_is_in_sim_metrics_validation(self, block):
        claim = block["static"]["claim"]
        assert claim["evidence_location"] == "sim_metrics.validation"
        assert claim["evidence_episodes"] == 20
        assert claim["evidence_successes"] == 0
        assert claim["evidence_threshold"] == 0.0
        for key in ("certified", "episodes", "successes", "threshold"):
            assert key in claim["evidence_keys"]

    def test_one_module_reads_the_claim(self, block):
        claim = block["static"]["claim"]
        assert claim["claim_readers"] == ["isonome/cli.py"]
        assert claim["claim_reader_count"] == 1

    def test_one_module_reads_the_evidence_and_it_is_unwired(self, block):
        claim = block["static"]["claim"]
        assert claim["evidence_readers"] == [
            "isonome/core/unified_calibration_cache.py"
        ]

    def test_the_read_path_reads_created_at_into_age_s(self, block):
        claim = block["static"]["claim"]
        owner = block["static"]["owner"]
        assert claim["meta_created_at_present"] is True
        # no stored age field on the snapshot: age is computed on read (DEP-070)
        assert claim["snapshot_has_age_field"] is False
        assert owner["report"]["payload_has_created_at"] is False
        assert owner["report"]["payload_has_age"] is True
        pc = owner["pin_channel"]
        assert pc["entry_age_s"] == 86400.0
        assert pc["entry_age_reason"] == "max_age_exceeded"
        assert pc["is_stale_24h"] is True
        assert pc["get_refuses_stale"] is True

    def test_meta_has_created_at_and_nothing_that_could_hold_a_pin(self, block):
        claim = block["static"]["claim"]
        assert claim["owner_field_matches"] == []
        assert claim["meta_keys"] == [
            "created_at",
            "key",
            "namespace",
            "revision",
            "topology_vector",
        ]

    def test_no_monitor_identifiers_in_the_framework(self, block):
        mon = block["static"]["monitor"]
        assert mon["implemented"] is False
        assert mon["definitions_in_source"] == []

    def test_contract_threshold_is_read_not_assumed(self, block):
        from isonome.praxis.calibration.config import CalibrationConfig

        cfg = CalibrationConfig(
            task_type="reach", vla_version="x", output_dir=Path("/tmp/x")
        )
        assert (
            block["static"]["monitor"]["p0_contract"]
            == cfg.validation.success_rate_threshold
        )
        assert block["static"]["monitor"]["p0_contract"] == 0.99

    def test_the_monitor_is_a_mixture_over_far_alternatives(self, block):
        mon = block["static"]["monitor"]
        assert mon["alternative_grid"] == [0.40, 0.55, 0.70, 0.85, 0.93, 0.97]
        assert mon["threshold_e"] == 1.0 / mon["alpha"]
        assert all(a < mon["p0_contract"] for a in mon["alternative_grid"])

    def test_the_get_signature_takes_a_clock(self, block):
        pin = block["static"]["owner"]["pin"]
        assert pin["get_signature"] == [
            "self",
            "key",
            "namespace",
            "revision",
            "now",
            "max_age",
        ]
        assert pin["get_accepts_now_or_max_age"] is True

    def test_the_lookup_has_age_and_stale_flags(self, block):
        pin = block["static"]["owner"]["pin"]
        assert pin["lookup_has_max_age"] is True
        assert pin["lookup_has_allow_stale"] is True
        assert pin["lookup_has_json_flag"] is False
        assert pin["lookup_refusal_mentions_age"] is True
        assert "--include-uncertified" in pin["lookup_options"]
        assert pin["owner_field_matches"] == []

    def test_two_put_sites_and_one_get_site(self, block):
        owner = block["static"]["owner"]
        assert owner["refresh"]["put_call_site_count"] == 2
        assert owner["report"]["get_call_sites"] == ["isonome/cli.py:585"]
        assert owner["refresh"]["loop_modules_with_cache_access"] == []

    def test_the_join_does_not_exist(self, block):
        joint = block["static"]["owner"]["joint"]
        assert joint["modules_importing_both_cache_and_calibrator"] == []
        assert joint["modules_importing_both_count"] == 0

    def test_static_reports_a_missing_source(self, tmp_path):
        out = analyze(tmp_path)
        assert out["available"] is False
        assert "pipeline.py" in out["error"]


# ── measured behaviour ───────────────────────────────────────────────


class TestMeasured:
    def test_null_ever_alarm_holds_alpha_at_both_p0s(self, block):
        m = block["measured"]
        assert m["null_claim"]["ever_alarm_rate"] == 0.025
        assert m["null_contract"]["ever_alarm_rate"] == 0.028
        assert m["null_claim"]["ever_alarm_rate"] <= ALPHA
        assert m["null_contract"]["ever_alarm_rate"] <= ALPHA

    def test_a_repeated_fixed_test_is_not_a_monitor(self, block):
        fixed = block["measured"]["repeated_fixed_test"]
        assert fixed["ever_alarm_rate"] == 0.415
        assert fixed["single_final_test_rate"] < 0.07

    def test_delay_point_before_contract(self, block):
        dc = block["measured"]["delay_claim_p0"]
        dk = block["measured"]["delay_contract_p0"]
        assert [
            dc[p]["e_median"] for p in ("0.97", "0.95", "0.90", "0.85", "0.70")
        ] == [
            129,
            68,
            15,
            10,
            4,
        ]
        assert [
            dk[p]["e_median"] for p in ("0.97", "0.95", "0.90", "0.85", "0.70")
        ] == [
            274,
            72,
            24,
            11,
            5,
        ]
        for p in dc:
            assert dc[p]["e_median"] <= dk[p]["e_median"]

    def test_the_window_comparator_has_a_floor_and_a_blind_band(self, block):
        dk = block["measured"]["delay_contract_p0"]
        assert dk["0.90"]["window_median"] >= 200
        assert dk["0.97"]["window_alarm_rate"] < 1.0
        assert dk["0.97"]["window_median"] > dk["0.97"]["e_median"]

    def test_the_direction_12_stream_evidence(self, block):
        m = block["measured"]
        assert m["drift_0.70_at_400_claim"] == {"log10_e": 160.458, "alarmed": True}
        assert m["drift_0.70_at_400_contract"] == {"log10_e": 134.326, "alarmed": True}

    def test_the_disagreement_is_mechanical(self, block):
        ev = block["measured"]["disagreement"]
        assert ev["window_accuracy"] == 0.7
        assert ev["window_ece"] == 0.25
        assert ev["n_eff"] == 200
        assert ev["gap_vs_reference_claim"] == 0.294
        assert ev["outcomes"] == 400

    def test_the_monitor_is_deterministic(self):
        from dashboard.stale_cert import _null_false_alarm

        first = _null_false_alarm(50, 500, 0.99, seed=7)
        second = _null_false_alarm(50, 500, 0.99, seed=7)
        assert first == second


# ── contract + flags ──────────────────────────────────────────────────


class TestContract:
    def test_all_statements_hold(self, block):
        assert block["contract_held"] == block["contract_total"] == 7
        assert all(block["contract"].values())

    def test_flags_report_dep070_closed_and_the_other_two_open(self, block):
        flags = block["flags"]
        assert flags["dep069"] is True
        assert flags["dep070"] is False
        assert flags["dep071"] is True
        assert flags["monitor_implemented"] is False
        assert flags["claim_carries_evidence"] is False
        assert flags["age_on_read"] is True
        assert flags["pin_channel_reads_age"] is True

    def test_open_items_are_the_two_remaining_blockers(self, block):
        assert block["open_items"] == ["DEP-069", "DEP-071"]

    def _parts(self, block):
        st = block["static"]
        return (
            copy.deepcopy(st["claim"]),
            copy.deepcopy(st["monitor"]),
            copy.deepcopy(st["owner"]),
            copy.deepcopy(block["measured"]),
        )

    def test_a_claim_that_carries_episodes_fails_the_claim_statement(self, block):
        claim, mon, owner, measured = self._parts(block)
        claim["claim_carries_episodes"] = True
        assert (
            _contract(claim, mon, owner, measured)[
                "claim_is_a_point_estimate_without_n"
            ]
            is False
        )

    def test_a_dropped_evidence_key_fails_the_evidence_statement(self, block):
        claim, mon, owner, measured = self._parts(block)
        claim["evidence_keys"] = ["certified", "success_rate"]
        assert (
            _contract(claim, mon, owner, measured)[
                "evidence_lives_in_sim_metrics_validation"
            ]
            is False
        )

    def test_a_second_evidence_reader_fails_the_evidence_statement(self, block):
        claim, mon, owner, measured = self._parts(block)
        claim["evidence_readers"] = [
            "isonome/core/unified_calibration_cache.py",
            "isonome/cognition/pillar.py",
        ]
        assert (
            _contract(claim, mon, owner, measured)[
                "evidence_lives_in_sim_metrics_validation"
            ]
            is False
        )

    def test_a_third_put_site_fails_the_entry_point_statement(self, block):
        claim, mon, owner, measured = self._parts(block)
        owner["refresh"]["put_call_site_count"] = 3
        assert (
            _contract(claim, mon, owner, measured)["entry_points_are_two_put_one_get"]
            is False
        )

    def test_a_loop_importer_fails_the_loop_statement(self, block):
        claim, mon, owner, measured = self._parts(block)
        owner["refresh"]["loop_modules_with_cache_access"] = [
            "isonome/cognition/pillar.py"
        ]
        assert (
            _contract(claim, mon, owner, measured)["loop_never_touches_the_cache"]
            is False
        )

    def test_an_alarm_rate_above_alpha_fails_the_monitor_statement(self, block):
        claim, mon, owner, measured = self._parts(block)
        measured["null_contract"]["ever_alarm_rate"] = 0.06
        assert (
            _contract(claim, mon, owner, measured)[
                "monitor_is_anytime_valid_not_repeated"
            ]
            is False
        )

    def test_a_fixed_test_that_stops_firing_fails_the_monitor_statement(self, block):
        claim, mon, owner, measured = self._parts(block)
        measured["repeated_fixed_test"]["ever_alarm_rate"] = 0.03
        assert (
            _contract(claim, mon, owner, measured)[
                "monitor_is_anytime_valid_not_repeated"
            ]
            is False
        )

    def test_reversed_delay_order_fails_the_delay_statement(self, block):
        claim, mon, owner, measured = self._parts(block)
        measured["delay_claim_p0"]["0.97"]["e_median"] = 999
        assert (
            _contract(claim, mon, owner, measured)[
                "delay_orders_point_before_contract_and_e_before_window"
            ]
            is False
        )

    def test_an_e_process_slower_than_the_window_fails_the_delay_statement(self, block):
        claim, mon, owner, measured = self._parts(block)
        measured["delay_claim_p0"]["0.70"]["window_median"] = 2
        assert (
            _contract(claim, mon, owner, measured)[
                "delay_orders_point_before_contract_and_e_before_window"
            ]
            is False
        )

    def test_an_owner_field_fails_the_pin_statement(self, block):
        claim, mon, owner, measured = self._parts(block)
        owner["pin"]["owner_field_matches"] = ["expires_at"]
        assert (
            _contract(claim, mon, owner, measured)[
                "stale_is_a_read_path_predicate"
            ]
            is False
        )

    def test_losing_the_now_parameter_fails_the_pin_statement(self, block):
        claim, mon, owner, measured = self._parts(block)
        owner["pin"]["get_accepts_now_or_max_age"] = False
        assert (
            _contract(claim, mon, owner, measured)[
                "stale_is_a_read_path_predicate"
            ]
            is False
        )

    def test_losing_the_max_age_flag_fails_the_pin_statement(self, block):
        claim, mon, owner, measured = self._parts(block)
        owner["pin"]["lookup_has_max_age"] = False
        assert (
            _contract(claim, mon, owner, measured)[
                "stale_is_a_read_path_predicate"
            ]
            is False
        )

    def test_losing_the_allow_stale_flag_fails_the_pin_statement(self, block):
        claim, mon, owner, measured = self._parts(block)
        owner["pin"]["lookup_has_allow_stale"] = False
        assert (
            _contract(claim, mon, owner, measured)[
                "stale_is_a_read_path_predicate"
            ]
            is False
        )

    def test_a_refusal_that_forgets_age_fails_the_pin_statement(self, block):
        claim, mon, owner, measured = self._parts(block)
        owner["pin"]["lookup_refusal_mentions_age"] = False
        assert (
            _contract(claim, mon, owner, measured)[
                "stale_is_a_read_path_predicate"
            ]
            is False
        )

    def test_a_payload_without_age_s_fails_the_pin_statement(self, block):
        claim, mon, owner, measured = self._parts(block)
        owner["report"]["payload_has_age"] = False
        assert (
            _contract(claim, mon, owner, measured)[
                "stale_is_a_read_path_predicate"
            ]
            is False
        )

    def test_a_payload_that_echoes_created_at_fails_the_pin_statement(self, block):
        claim, mon, owner, measured = self._parts(block)
        owner["report"]["payload_has_created_at"] = True
        assert (
            _contract(claim, mon, owner, measured)[
                "stale_is_a_read_path_predicate"
            ]
            is False
        )

    def test_a_join_would_fail_the_pin_statement(self, block):
        claim, mon, owner, measured = self._parts(block)
        owner["joint"]["modules_importing_both_count"] = 1
        assert (
            _contract(claim, mon, owner, measured)[
                "stale_is_a_read_path_predicate"
            ]
            is False
        )

    def test_a_snapshot_without_created_at_fails_the_pin_statement(self, block):
        claim, mon, owner, measured = self._parts(block)
        owner["report"]["meta_has_created_at"] = False
        assert (
            _contract(claim, mon, owner, measured)[
                "stale_is_a_read_path_predicate"
            ]
            is False
        )


# ── server wiring ─────────────────────────────────────────────────────


class TestServerWiring:
    def test_state_carries_the_block(self, block):
        from dashboard.server import LiveAgent

        la = LiveAgent()
        state = extract_agent_state(la.agent)
        sc = state["stale_cert"]
        assert sc["available"] is True
        assert sc["contract_held"] == sc["contract_total"] == 7
        assert sc["flags"]["dep069"] is True
        assert sc["flags"]["dep070"] is False
        assert sc["flags"]["dep071"] is True
        assert sc["open_items"] == ["DEP-069", "DEP-071"]

    def test_static_block_is_cached(self):
        _STALE_CERT_CACHE.clear()
        first = _stale_cert_state()
        assert str(_PROJECT_ROOT) in _STALE_CERT_CACHE
        assert _stale_cert_state() is first

    def test_live_reads_the_reasoning_calibrator(self, block):
        from dashboard.server import LiveAgent

        la = LiveAgent()
        for _ in range(4):
            la.tick()
        sc = extract_agent_state(la.agent)["stale_cert"]
        live = sc["live"]["reasoning"]
        assert live is not None
        assert live["window_n"] >= 1
        assert 0 <= live["window_successes"] <= live["window_n"]
        assert isinstance(live["log10_e_contract"], float)
        assert isinstance(live["log10_e_claim"], float)
        assert isinstance(live["alarm_contract"], bool)
        # nothing in the loop holds a claim to age
        assert live["claim_attached"] is False
        assert live["age_s"] is None

    def test_live_block_absent_without_a_calibrator(self, block):
        class _NoCognition:
            cognition = None

        out = _stale_cert_state_for(_NoCognition())
        assert out["live"]["reasoning"] is None

    def test_live_reading_is_read_only(self, block):
        from dashboard.server import LiveAgent

        la = LiveAgent()
        for _ in range(3):
            la.tick()
        before = la.agent.tick_count
        preds_before = list(la.agent.cognition.reasoning.calibrator._predictions)
        _stale_cert_state_for(la.agent)
        assert la.agent.tick_count == before
        assert (
            list(la.agent.cognition.reasoning.calibrator._predictions) == preds_before
        )


# ── panel markup ──────────────────────────────────────────────────────


class TestPanelMarkup:
    def test_panel_exists_in_html(self):
        html = _DASHBOARD_HTML.read_text()
        assert 'id="sc-panel"' in html
        assert "CERTIFICATION &middot; AGE IS NOT THE PREDICATE" in html
        for el in (
            "sc-badge",
            "sc-claim",
            "sc-carries",
            "sc-evidence",
            "sc-claimreaders",
            "sc-evidreaders",
            "sc-age",
            "sc-ownerfields",
            "sc-write",
            "sc-monitor",
            "sc-impl",
            "sc-null",
            "sc-fixed",
            "sc-delayk",
            "sc-delayc",
            "sc-window",
            "sc-pin",
            "sc-sites",
            "sc-joint",
            "sc-live",
            "sc-tbody",
            "sc-dbody",
            "sc-contract-tbody",
            "sc-note",
        ):
            assert f'id="{el}"' in html, el

    def test_render_is_dispatched(self):
        html = _DASHBOARD_HTML.read_text()
        assert "function renderStaleCert(state)" in html
        assert "renderStaleCert(state);" in html

    def test_no_doubled_escapes_in_the_new_render(self):
        html = _DASHBOARD_HTML.read_text()
        start = html.index("function renderStaleCert(state)")
        end = html.index("function renderArbitration(state)")
        body = html[start:end]
        assert "\\\\u" not in body
        assert '\\\\"' not in body


# ── headless render ─────────────────────────────────────────────────


@pytest.fixture(scope="module")
def rendered(tmp_path_factory, block):
    from dashboard.server import LiveAgent

    la = LiveAgent()
    for _ in range(4):
        la.tick()
    payload = extract_agent_state(la.agent)
    tmp = tmp_path_factory.mktemp("scrender")
    payload_path = tmp / "payload.json"
    payload_path.write_text(json.dumps(payload))
    script = tmp / "harness.js"
    script.write_text(_NODE_HARNESS)
    proc = subprocess.run(
        ["node", str(script), str(_DASHBOARD_HTML), str(payload_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


@pytest.mark.skipif(not _node_available(), reason="node is not installed")
class TestRender:
    def test_badge_reads_the_three_open_items(self, rendered):
        assert rendered["badge"] == "OPEN \u00b7 AGE IS NOT THE PREDICATE"
        assert rendered["badgeClass"] == "desc-badge desc-over"

    def test_claim_cells_render(self, rendered):
        assert (
            rendered["claim"]
            == "certified true \u00b7 success_rate 0 \u00b7 1 iteration(s)"
        )
        assert rendered["carries"].startswith(
            "no \u00b7 episodes/successes/threshold absent"
        )
        assert (
            rendered["evidence"]
            == "sim_metrics.validation: episodes 20 \u00b7 successes 0 \u00b7 threshold 0"
        )
        assert rendered["claimreaders"] == "isonome/cli.py"
        assert rendered["evidreaders"] == "isonome/core/unified_calibration_cache.py"
        assert (
            rendered["age"]
            == "none \u00b7 meta.created_at present, read into age_s at lookup (max_age bound)"
        )
        assert rendered["ownerfields"] == "0 in meta + manifest"
        assert "one real run, 20 episodes, threshold 0" in rendered["write"]

    def test_monitor_cells_render(self, rendered):
        assert (
            rendered["monitor"]
            == "\u03b1 0.05 \u00b7 threshold e 20 \u00b7 6 alternatives \u00b7 horizon 2000 \u00b7 p0 0.994 / 0.99"
        )
        assert rendered["impl"] == "0 identifiers (no monitor in isonome/)"
        assert (
            rendered["nulls"]
            == "0.025 (claim p0) \u00b7 0.028 (contract p0) at \u03b1 0.05"
        )
        assert (
            rendered["fixed"]
            == "0.415 ever-alarm \u00b7 0.062 if tested once at the end"
        )
        assert rendered["delayk"] == "274 / 72 / 24 / 11 / 5 outcomes"
        assert rendered["delayc"] == "129 / 68 / 15 / 10 / 4 outcomes"
        assert (
            rendered["window"]
            == "floor 200 \u00b7 at 0.97 alarm rate 0.66 \u00b7 median 1166"
        )

    def test_owner_cells_render(self, rendered):
        assert (
            rendered["pin"]
            == "get(self,key,namespace,revision,now,max_age) \u00b7 now/max_age yes "
            "\u00b7 --max-age yes \u00b7 --allow-stale yes \u00b7 --json no "
            "\u00b7 refusal mentions age yes"
        )
        assert (
            rendered["pinch"]
            == "fresh rc 0 \u00b7 24 h rc 4 \u00b7 --allow-stale rc 0 \u00b7 age 86400 s "
            "\u00b7 payload age_s yes \u00b7 refusal names age yes"
        )
        assert (
            rendered["sites"]
            == "2 put \u00b7 1 get \u00b7 0 loop module(s) with cache access"
        )
        assert rendered["joint"] == "0 module(s) import cache + calibrator"

    def test_live_cell_reads_the_calibrator(self, rendered):
        assert "log10 e" in rendered["live"]
        assert "no alarm" in rendered["live"]
        assert "claim not attached, no age" in rendered["live"]

    def test_flags_name_the_open_items_and_the_closed_pin_channel(self, rendered):
        assert "DEP-069 \u00b7 NO MONITOR, NO JOIN" in rendered["flags"]
        assert "OPEN \u00b7 DEP-069" in rendered["flags"]
        assert "CLEAR \u00b7 DEP-070 \u00b7 AGE READ, PIN ON THE READ PATH" in rendered["flags"]
        assert "DEP-071 \u00b7 THE CLAIM CARRIES NO EVIDENCE" in rendered["flags"]
        assert "2 FOLLOW-UPS: DEP-069 \u00b7 DEP-071" in rendered["flags"]
        assert rendered["flags"].count("credit-flag-active") == 3

    def test_claim_table_has_seven_rows(self, rendered):
        assert rendered["tbody"].count("<tr>") == 7
        assert rendered["tbody"].count("credit-bad") >= 5

    def test_delay_table_has_five_rows(self, rendered):
        assert rendered["dbody"].count("<tr>") == 5

    def test_contract_table_has_seven_passing_rows(self, rendered):
        assert rendered["ctbody"].count("<tr>") == 7
        assert rendered["ctbody"].count("PASS") == 7
        assert "FAIL" not in rendered["ctbody"]

    def test_warning_carries_the_three_numbers(self, rendered):
        assert rendered["warningDisplay"] == "block"
        assert "DIRECTION 14 OPEN" in rendered["warning"]
        assert "carries no episodes, successes or threshold" in rendered["warning"]
        assert "the read path has no age and no pin" not in rendered["warning"]
        assert "no anytime-valid monitor exists" in rendered["warning"]
        assert "gap 0.294" in rendered["warning"]

    def test_note_names_the_probe_and_direction_14(self, rendered):
        assert "examples/stale_cert_probe.py" in rendered["note"]
        assert "cells A\u2013D" in rendered["note"]
        assert "Direction 14" in rendered["note"]
        assert "DEP-069" in rendered["note"]


@pytest.mark.skipif(not _node_available(), reason="node is not installed")
class TestRenderRegression:
    def test_a_broken_contract_renders_a_warning(self, tmp_path, block):
        from dashboard.server import LiveAgent

        la = LiveAgent()
        payload = extract_agent_state(la.agent)
        broken = copy.deepcopy(block)
        broken["contract"]["stale_is_a_read_path_predicate"] = False
        payload["stale_cert"] = {
            "available": True,
            "static": broken["static"],
            "measured": broken["measured"],
            "live": payload["stale_cert"]["live"],
            "flags": broken["flags"],
            "contract": broken["contract"],
            "contract_held": 6,
            "contract_total": 7,
            "open_items": broken["open_items"],
        }
        payload_path = tmp_path / "payload.json"
        payload_path.write_text(json.dumps(payload))
        script = tmp_path / "harness.js"
        script.write_text(_NODE_HARNESS)
        proc = subprocess.run(
            ["node", str(script), str(_DASHBOARD_HTML), str(payload_path)],
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert proc.returncode == 0, proc.stderr
        out = json.loads(proc.stdout)
        assert "STALE CERTIFICATION CONTRACT" in out["warning"]
        assert out["ctbody"].count("FAIL") == 1
        assert out["contract"] == "6/7"

    def test_a_closed_block_renders_the_closed_badge(self, tmp_path, block):
        from dashboard.server import LiveAgent

        la = LiveAgent()
        payload = extract_agent_state(la.agent)
        closed = copy.deepcopy(payload["stale_cert"])
        closed["flags"] = {
            "dep069": False,
            "dep070": False,
            "dep071": False,
            "monitor_implemented": True,
            "claim_carries_evidence": True,
            "age_on_read": True,
        }
        payload["stale_cert"] = closed
        payload_path = tmp_path / "payload.json"
        payload_path.write_text(json.dumps(payload))
        script = tmp_path / "harness.js"
        script.write_text(_NODE_HARNESS)
        proc = subprocess.run(
            ["node", str(script), str(_DASHBOARD_HTML), str(payload_path)],
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert proc.returncode == 0, proc.stderr
        out = json.loads(proc.stdout)
        assert out["badge"] == "CLOSED \u00b7 MONITOR, AGE AND EVIDENCE PRESENT"
        assert out["badgeClass"] == "desc-badge"
        assert out["warningDisplay"] == "none"
        assert "CLEAR \u00b7 " in out["flags"]

    def test_missing_block_renders_no_data(self, tmp_path):
        payload_path = tmp_path / "payload.json"
        payload_path.write_text(json.dumps({"stale_cert": None}))
        script = tmp_path / "harness.js"
        script.write_text(_NODE_HARNESS)
        proc = subprocess.run(
            ["node", str(script), str(_DASHBOARD_HTML), str(payload_path)],
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert proc.returncode == 0, proc.stderr
        out = json.loads(proc.stdout)
        assert out["badge"] == "NO DATA"
        assert out["claim"] == "--"
        assert out["tbody"] == ""
        assert out["ctbody"] == ""
        assert out["flags"] == ""
