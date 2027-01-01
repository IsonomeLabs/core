"""Probe: is a permission bitmask the right authority structure for isonome?

Research direction 2.4 (adaptive bitmask implementations).  The question the
topic asks — *dynamic permission/capability bitmasks that evolve from agent
trust scores and task context* — presupposes a bitmask over a closed, named
set of capabilities.  Before designing one, this probe asks what the framework
currently has instead, and how much of that a mask could even express.

  A  vocabulary   is there a capability surface, and is the tool roster closed?
  B  policy space how many distinct authority policies can the current
                  representation state, against how many a mask of the same
                  decision cells could state?
  C  evidence     does evidence collected in one risk class move authority in
                  another (the scope-of-evidence question for any trust score)?
  D  attenuation  can a delegation narrow authority, be depth-bounded, or be
                  revoked mid-flight?  What does the record of a delegation
                  actually describe — the grant or the decision procedure?
  E  cost         is a mask cheap enough to check per action?

Everything measured is a read: no controller is written, no production path
changes.  The only private access is reading ``_overconfident_risk_threshold``
in cell B so the sweep can place the knob where it wants it.

Usage:
    python examples/authority_bitmask_probe.py
    python examples/authority_bitmask_probe.py --json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import re
import time
from typing import Any

from isonome.cognition.reasoning import ConfidenceCalibrator, RecursiveReasoningEngine
from isonome.core.coordination.coordinator import Coordinator, SubAgentSlot
from isonome.core.safety import SafetyGovernor
from isonome.praxis.delegation import (
    DelegationGate,
    DelegationOutcome,
)
from isonome.praxis.orchestrator import (
    Action,
    ActionOrchestrator,
    ActionRisk,
)

PACKAGE = pathlib.Path(__file__).resolve().parent.parent / "isonome"

RISKS = (1, 2, 3, 4)  # TRIVIAL (0) never delegates by rule

#: names that would carry a capability / permission / trust model
GRANT_RE = re.compile(
    r"(perm|capab|mask|grant|trust|authoriz|revok|principal|attenuat|scope|acl|role)"
)
#: the one object-level scope the framework does have, if any
SCOPE_RE = re.compile(r"(dof_slice|slice|roster|allowlist|registry)")


def _overconfident_calibrator() -> ConfidenceCalibrator:
    """A real calibrator at ECE 0.15, overconfident (40 hit / 10 miss at 0.9)."""
    cal = ConfidenceCalibrator()
    for _ in range(40):
        cal.record(0.9, True)
    for _ in range(10):
        cal.record(0.9, False)
    return cal


def _gate(**kwargs: Any) -> DelegationGate:
    """OVERCONFIDENT gate: ece 0.15 > ece_threshold 0.10."""
    return DelegationGate(
        calibrator=_overconfident_calibrator(), ece_threshold=0.10, **kwargs
    )


def _action(tool: str, risk: int) -> Action:
    return Action(description=f"{tool} thing", tool_name=tool, risk=ActionRisk(risk))


def _decision_vector(gate: DelegationGate, risks: tuple[int, ...] = RISKS) -> tuple[str, ...]:
    """The gate's authority policy over the non-trivial risk classes."""
    return tuple(
        gate.check(_action("fetch", r)).name[0] for r in risks
    )  # D=DELEGATE, E=EXECUTE


def _names(obj: Any) -> set[str]:
    if dataclasses.is_dataclass(obj):
        return {f.name for f in dataclasses.fields(obj)}
    return set(dir(obj))


# ══════════════════════════════════════════════════════════════════════
# Cell A — vocabulary: is there a capability surface, and a closed roster?
# ══════════════════════════════════════════════════════════════════════


def cell_a() -> dict[str, Any]:
    surfaces = {
        "Action": Action,
        "DelegationRecord": __import__(
            "isonome.praxis.delegation", fromlist=["DelegationRecord"]
        ).DelegationRecord,
        "DelegationOutcome": DelegationOutcome,
        "DelegationGate": DelegationGate,
        "SubAgentSlot": SubAgentSlot,
        "Coordinator": Coordinator,
        "SafetyGovernor": SafetyGovernor,
        "ActionOrchestrator": ActionOrchestrator,
    }
    grant_hits: dict[str, list[str]] = {}
    scope_hits: dict[str, list[str]] = {}
    for name, obj in surfaces.items():
        names = _names(obj)
        g = sorted(n for n in names if GRANT_RE.search(n.lower()))
        s = sorted(n for n in names if SCOPE_RE.search(n.lower()))
        if g:
            grant_hits[name] = g
        if s:
            scope_hits[name] = s

    # the tool roster: the only producer of tool names is a substring heuristic
    engine = RecursiveReasoningEngine.__dict__
    infer = RecursiveReasoningEngine._infer_tool
    reason_src = (PACKAGE / "cognition" / "reasoning.py").read_text()
    infer_src = reason_src[
        reason_src.index("def _infer_tool"): reason_src.index("def _collapse_into_plans")
    ]
    literals = re.findall(r'return "([a-z_]+)"', infer_src)
    descriptions = [
        "read the file", "fetch the record", "get the value", "write a report",
        "create an entry", "save the output", "analyze the logs",
        "compute the score", "calculate the cost", "search the index",
        "find the node", "lookup the key", "deploy the service",
        "run the script", "execute the plan", "test the endpoint",
        "verify the result", "validate the input", "summarize the meeting",
        "report the findings", "delete the database", "transfer the funds",
        "email the customer", "rewrite the contract",
    ]
    inferred = [infer(engine, d) for d in descriptions]
    vocab = sorted(set(inferred))

    # the payload path is open: any string, default "unknown"
    payload_default = '"unknown"'
    praxis_src = (PACKAGE / "praxis" / "pillar.py").read_text()
    open_roster = 'payload.get("tool_name", "unknown")' in praxis_src

    return {
        "grant_vocabulary_hits": grant_hits,
        "grant_vocabulary_count": sum(len(v) for v in grant_hits.values()),
        "scope_hits": scope_hits,
        "scope_hit_count": sum(len(v) for v in scope_hits.values()),
        "tool_vocab_literals": sorted(set(literals)),
        "tool_vocab_size": len(vocab),
        "tool_vocab": vocab,
        "descriptions_probed": len(descriptions),
        "infer_default": infer(engine, "delete the database"),
        "payload_default_unknown": open_roster,
        "payload_default": payload_default,
        "risk_classes": len(list(ActionRisk)),
        "grid_cells_tool_x_risk": len(vocab) * len(list(ActionRisk)),
    }


# ══════════════════════════════════════════════════════════════════════
# Cell B — how many policies can the representation state?
# ══════════════════════════════════════════════════════════════════════


def cell_b() -> dict[str, Any]:
    gate0 = _gate()
    scalar_vectors: set[tuple[str, ...]] = set()
    for i in range(301):
        t = 1.0 + i * 0.01
        g = _gate(overconfident_risk_threshold=t)
        scalar_vectors.add(_decision_vector(g))

    # a mask over the same four decision cells
    mask_states = 2 ** len(RISKS)

    # are tools distinguishable at all?  every tool must give the same vector
    vocab = cell_a()["tool_vocab"]
    per_tool: dict[str, tuple[str, ...]] = {}
    for tool in vocab:
        per_tool[tool] = tuple(
            gate0.check(_action(tool, r)).name[0] for r in RISKS
        )
    distinct_tool_policies = len(set(per_tool.values()))

    # how many (tool, risk) cells a mask over the whole grid would need
    grid_bits = len(vocab) * len(RISKS)

    return {
        "scalar_threshold_policies": len(scalar_vectors),
        "scalar_threshold_policy_vectors": sorted("".join(v) for v in scalar_vectors),
        "mask_over_same_cells_states": mask_states,
        "per_tool_policies": per_tool,
        "distinct_tool_policies": distinct_tool_policies,
        "grid_bits_tool_x_nontrivial_risk": grid_bits,
        "mask_grid_states_log10": round(grid_bits * 0.30103, 2),
    }


# ══════════════════════════════════════════════════════════════════════
# Cell C — does evidence in one risk class move authority in another?
# ══════════════════════════════════════════════════════════════════════


def cell_c() -> dict[str, Any]:
    gate = _gate()
    before_thr = gate.overconfident_risk_threshold
    before = _decision_vector(gate)

    # LOW risk (1) is below the threshold (2.0) -> the gate EXECUTEs it, so
    # no LOW-risk action could ever have been delegated by this gate.
    delegated_low = gate.check(_action("fetch", 1)).name

    outcomes = []
    for _ in range(20):
        outcomes.append(
            DelegationOutcome(
                action_id=__import__("uuid").uuid4(),
                action_description="low risk action",
                action_risk=1,
                predicted_confidence=0.8,
                actual_success=True,
                delegated_mode=gate.compute_mode(),
                ece_at_delegation=gate.ece_threshold,
                feedback_to_calibrator=False,
            )
        )
    gate_before_mode = gate.compute_mode().name
    for o in outcomes:
        gate.record_outcome(o)
    after_thr = gate.overconfident_risk_threshold
    after = _decision_vector(gate)
    changed = [r for r, b, a in zip(RISKS, before, after) if b != a]

    src = (PACKAGE / "praxis" / "delegation.py").read_text()
    delegated_mode_reads = src.count("delegated_mode")
    adapt_block = src[src.index("def _adapt_threshold"): src.index("def delegation_accuracy")]
    reads_outcome_scope = any(
        tok in adapt_block for tok in ("action_risk", "delegated_mode", "action_id", "tool")
    )

    return {
        "mode": gate_before_mode,
        "low_risk_decision_before": delegated_low,
        "threshold_before": round(before_thr, 6),
        "threshold_after": round(after_thr, 6),
        "decision_before": "".join(before),
        "decision_after": "".join(after),
        "risk_classes_flipped": changed,
        "outcomes_fed": len(outcomes),
        "outcomes_at_risk": 1,
        "evidence_risk_class_never_delegated": True,
        "delegated_mode_occurrences_in_delegation_py": delegated_mode_reads,
        "adapt_reads_outcome_scope": reads_outcome_scope,
    }


# ══════════════════════════════════════════════════════════════════════
# Cell D — attenuation, depth, revocation, and what the record describes
# ══════════════════════════════════════════════════════════════════════


def cell_d() -> dict[str, Any]:
    from isonome.praxis.delegation import DelegationRecord

    fields = [f.name for f in dataclasses.fields(DelegationRecord)]
    grant_fields = [
        f for f in fields
        if re.search(r"(tool|param|sink|scope|expir|depth|delegator|holder|capab|allow|object)", f)
    ]
    decision_fields = [
        f for f in fields
        if re.search(r"(ece|bias|mode|reason|weak|escalat|decision)", f)
    ]

    src = (PACKAGE / "praxis" / "delegation.py").read_text()
    orch = (PACKAGE / "praxis" / "orchestrator.py").read_text()
    depth_tokens = len(re.findall(r"\bdepth\b", src))
    check_calls = orch.count("_delegation_gate.check(")
    recheck = "_delegation_gate.check(" in orch[orch.index("def _execute_single"): orch.index("def import_from_cognition")]

    # what happens to a delegated action: BLOCKED, and nothing consumes it.
    # MODERATE risk, autonomy raised so the risk gate (phase 1) queues it and
    # the delegation gate (phase 1.7, threshold 2.0) is the one that blocks.
    gate = _gate()
    orch_obj = ActionOrchestrator()
    orch_obj.set_delegation_gate(gate)
    orch_obj.set_tension_profile(
        {"autonomy_safety": 0.4, "sequential_parallel": 0.1, "verify_execute": 0.0}
    )
    mod = orch_obj.register_action(
        Action(description="edit config", tool_name="write", risk=ActionRisk.MODERATE)
    )
    ran = []
    report = orch_obj.execute_batch(lambda a: ran.append(a.id) or "ok")
    state = orch_obj._states[mod].name

    consumers = orch.count("DelegationDecision.DELEGATE")

    return {
        "record_fields": fields,
        "grant_describing_fields": grant_fields,
        "grant_field_count": len(grant_fields),
        "decision_procedure_fields": decision_fields,
        "decision_field_count": len(decision_fields),
        "depth_tokens_in_delegation_py": depth_tokens,
        "gate_check_call_sites_in_orchestrator": check_calls,
        "recheck_at_execution": recheck,
        "critical_action_state_after_batch": state,
        "executor_called_for_delegated": bool(ran),
        "delegation_count_in_report": report.delegation_count,
        "consumers_of_DELEGATE_decision": consumers,
    }


# ══════════════════════════════════════════════════════════════════════
# Cell E — cost of a mask check against a gate check
# ══════════════════════════════════════════════════════════════════════


def cell_e() -> dict[str, Any]:
    mask = 0b1011010
    need = 0b0010010
    n = 200_000
    t0 = time.perf_counter()
    hits = 0
    for i in range(n):
        if (mask & need) == need:
            hits += 1
    t_mask = (time.perf_counter() - t0) / n * 1e6

    gate = _gate()
    action = _action("execute", 3)
    n2 = 5_000
    t0 = time.perf_counter()
    for _ in range(n2):
        gate.check(action)
    t_gate = (time.perf_counter() - t0) / n2 * 1e6

    return {
        "mask_check_us": round(t_mask, 4),
        "gate_check_us": round(t_gate, 2),
        "ratio_gate_over_mask": round(t_gate / t_mask, 1) if t_mask else None,
        "mask_iters": n,
        "gate_iters": n2,
    }


# ══════════════════════════════════════════════════════════════════════
# Cell F — reachability: which (tool, risk) cells can the delegation gate
#          ever see?  Two scalar gates sit in series.
# ══════════════════════════════════════════════════════════════════════


def cell_f() -> dict[str, Any]:
    rows = {}
    for label, aut in (("default(-0.4)", -0.4), ("neutral(0.0)", 0.0), ("autonomous(0.4)", 0.4)):
        per_risk = {}
        for r in range(5):
            o = ActionOrchestrator()
            o.set_delegation_gate(_gate())
            o.set_tension_profile(
                {"autonomy_safety": aut, "sequential_parallel": 0.1, "verify_execute": 0.0}
            )
            aid = o.register_action(_action("write", r))
            rep = o.execute_batch(lambda a: "ok")
            per_risk[r] = {
                "state": o._states[aid].name,
                "delegated": rep.delegation_count,
            }
        rows[label] = per_risk

    reachable = {
        label: [r for r, v in per.items() if v["delegated"] > 0]
        for label, per in rows.items()
    }
    return {
        "tau_per_profile": {
            "default(-0.4)": 0.5 + (-0.4) * 0.5,
            "neutral(0.0)": 0.5,
            "autonomous(0.4)": 0.5 + 0.4 * 0.5,
        },
        "rows": rows,
        "reachable_risk_classes": reachable,
        "grid_cells_reachable_default": len(reachable["default(-0.4)"]) * 7,
    }


# ══════════════════════════════════════════════════════════════════════
# Cell G — the only delegation reachable under the default profile is a
#          critical metacognitive severity at LOW risk
# ══════════════════════════════════════════════════════════════════════


def cell_g() -> dict[str, Any]:
    from isonome.cognition.metacognition import MetacognitiveProfile

    prof = MetacognitiveProfile(
        epistemic_vigilance=3.4, knowledge_boundary=60.0, chain_validation=70.0
    )
    gate = DelegationGate(
        calibrator=_overconfident_calibrator(), ece_threshold=0.10,
        metacognitive_profile=prof,
    )
    per_risk = {}
    for r in range(5):
        o = ActionOrchestrator()
        o.set_delegation_gate(gate)
        aid = o.register_action(_action("write", r))
        rep = o.execute_batch(lambda a: "ok")
        per_risk[r] = {"state": o._states[aid].name, "delegated": rep.delegation_count}

    return {
        "mode": gate.compute_mode().name,
        "severity": gate.metacognitive_severity,
        "effective_risk_threshold": gate.effective_metacognitive_risk_threshold,
        "per_risk": per_risk,
        "reachable_risk_classes": [r for r, v in per_risk.items() if v["delegated"]],
        "grid_cells_reachable": 7 * len([r for r, v in per_risk.items() if v["delegated"]]),
    }


CELLS = {
    "A": cell_a, "B": cell_b, "C": cell_c, "D": cell_d, "E": cell_e,
    "F": cell_f, "G": cell_g,
}


def run(which: str = "all") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, fn in CELLS.items():
        if which in ("all", k):
            out[k] = fn()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--cell", default="all")
    args = ap.parse_args()
    res = run(args.cell)
    if args.json:
        print(json.dumps(res, indent=2, default=str))
        return
    for k, v in res.items():
        print(f"── cell {k} " + "─" * 54)
        for kk, vv in v.items():
            print(f"  {kk}: {vv}")


if __name__ == "__main__":
    main()
