"""Tests pinning the measurements in ``examples/authority_bitmask_probe.py``.

Research direction 2.4 (adaptive bitmask implementations).  Each test pins one
number the research doc quotes, so the gap it describes cannot silently close
(or widen) without this file failing.
"""

from __future__ import annotations

import pytest

from examples.authority_bitmask_probe import (
    cell_a,
    cell_b,
    cell_c,
    cell_d,
    cell_e,
    cell_f,
    cell_g,
)


@pytest.fixture(scope="module")
def a() -> dict:
    return cell_a()


@pytest.fixture(scope="module")
def b() -> dict:
    return cell_b()


@pytest.fixture(scope="module")
def c() -> dict:
    return cell_c()


@pytest.fixture(scope="module")
def d() -> dict:
    return cell_d()


@pytest.fixture(scope="module")
def f() -> dict:
    return cell_f()


@pytest.fixture(scope="module")
def g() -> dict:
    return cell_g()


class TestCellAVocabulary:
    """There is no capability surface, and the tool roster is a substring heuristic."""

    def test_no_permission_vocabulary_on_authority_surfaces(self, a):
        assert a["grant_vocabulary_count"] == 0
        assert a["grant_vocabulary_hits"] == {}

    def test_only_scope_in_the_framework_is_a_joint_slice(self, a):
        assert a["scope_hit_count"] == 1
        assert a["scope_hits"] == {"SubAgentSlot": ["dof_slice"]}

    def test_tool_vocabulary_is_seven_names(self, a):
        assert a["tool_vocab_size"] == 7
        assert a["tool_vocab"] == [
            "analyze", "execute", "fetch", "report", "search", "validate", "write",
        ]

    def test_infer_tool_falls_back_to_execute(self, a):
        assert a["infer_default"] == "execute"

    def test_payload_path_accepts_any_tool_string(self, a):
        assert a["payload_default_unknown"] is True

    def test_grid_is_35_cells(self, a):
        assert a["risk_classes"] == 5
        assert a["grid_cells_tool_x_risk"] == 35


class TestCellBPolicySpace:
    """A scalar threshold states 4 policies; a 4-bit mask would state 16."""

    def test_scalar_threshold_states_four_policies(self, b):
        assert b["scalar_threshold_policies"] == 4
        assert b["scalar_threshold_policy_vectors"] == ["DDDD", "EDDD", "EEDD", "EEED"]

    def test_mask_over_same_cells_states_sixteen(self, b):
        assert b["mask_over_same_cells_states"] == 16

    def test_authority_is_tool_blind(self, b):
        assert b["distinct_tool_policies"] == 1
        assert len({tuple(v) for v in b["per_tool_policies"].values()}) == 1

    def test_full_grid_would_need_28_bits(self, b):
        assert b["grid_bits_tool_x_nontrivial_risk"] == 28


class TestCellCEvidenceScope:
    """Outcomes at a risk class the gate never delegates move authority elsewhere."""

    def test_low_risk_is_never_delegated_by_this_gate(self, c):
        assert c["low_risk_decision_before"] == "EXECUTE"
        assert c["outcomes_at_risk"] == 1

    def test_twenty_low_risk_successes_raise_the_threshold(self, c):
        assert c["threshold_before"] == pytest.approx(2.0)
        assert c["threshold_after"] > 2.0
        assert c["threshold_after"] == pytest.approx(2.856492, abs=1e-5)

    def test_moderate_risk_authority_flips(self, c):
        assert c["decision_before"] == "EDDD"
        assert c["decision_after"] == "EEDD"
        assert c["risk_classes_flipped"] == [2]

    def test_adaptation_reads_no_outcome_scope(self, c):
        assert c["adapt_reads_outcome_scope"] is False
        assert c["delegated_mode_occurrences_in_delegation_py"] >= 1


class TestCellDGrantVsJustification:
    """The delegation record is a record of the decision, not of the grant."""

    def test_record_has_no_grant_describing_field(self, d):
        assert d["grant_field_count"] == 0
        assert d["grant_describing_fields"] == []

    def test_record_describes_the_decision_procedure(self, d):
        assert d["decision_field_count"] == 8

    def test_no_depth_field_in_delegation(self, d):
        assert d["depth_tokens_in_delegation_py"] == 0

    def test_gate_is_consulted_once_and_not_at_execution(self, d):
        assert d["gate_check_call_sites_in_orchestrator"] == 1
        assert d["recheck_at_execution"] is False

    def test_delegated_action_is_quarantined_not_delegated(self, d):
        assert d["critical_action_state_after_batch"] == "BLOCKED"
        assert d["executor_called_for_delegated"] is False
        assert d["delegation_count_in_report"] == 1


class TestCellECost:
    """Cost is not the argument against a mask."""

    def test_mask_check_is_sub_microsecond(self):
        e = cell_e()
        assert e["mask_check_us"] < 1.0
        assert e["gate_check_us"] > 1.0
        assert e["ratio_gate_over_mask"] > 10


class TestCellFReachability:
    """Two scalar gates in series; the default profile delegates nothing."""

    def test_default_profile_delegates_no_risk_class(self, f):
        assert f["reachable_risk_classes"]["default(-0.4)"] == []
        assert f["grid_cells_reachable_default"] == 0

    def test_neutral_profile_reaches_only_moderate(self, f):
        assert f["reachable_risk_classes"]["neutral(0.0)"] == [2]

    def test_autonomous_profile_still_cannot_reach_high(self, f):
        assert 3 not in f["reachable_risk_classes"]["autonomous(0.4)"]

    def test_tau_values(self, f):
        assert f["tau_per_profile"]["default(-0.4)"] == pytest.approx(0.3)


class TestCellGMetacognitivePath:
    """The one delegation path under the default profile is critical severity at LOW."""

    def test_critical_profile_delegates_low_only(self, g):
        assert g["severity"] == "critical"
        assert g["effective_risk_threshold"] == 1
        assert g["reachable_risk_classes"] == [1]
        assert g["grid_cells_reachable"] == 7
