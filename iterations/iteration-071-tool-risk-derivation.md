# Iteration 071: THE DECLARATION BOUNDS THE PLAN — `Action.risk` is derived from the tool's annotations at plan import (DEP-064, P2)

**Date**: 2027-01-02
**Status**: Complete
**Role**: Improvement (cron role A, verified and landed from a tree that already carried the change)
**Depends on**: iteration-067 (DEP-062 P0 — the declaration, `ToolSpec.annotations`),
iteration-068 (DEP-063 P1 — the dispatcher, `ToolDispatcher`),
iteration-070 (dashboard TOOL RISK panel — the observation this fix is read against)
**Advances**: DEP-064 → RESOLVED. `isonome/praxis/orchestrator.py`: `derive_action_risk`,
`DESTRUCTIVE_RISK_FLOOR`, `READ_ONLY_RISK_CEILING`, `ActionOrchestrator(tool_catalog=)`,
`import_from_cognition(..., catalog=, derive_risk=)`; `PraxisPillar` passes its
`tool_catalog`; `praxis/__init__.py` exports the 3 names.

## Summary

Iteration-067 declared what each tool may do (`read_only`, `destructive`,
`idempotent`); iteration-068 routed `tool_name` to a handler; iteration-069 validated
`params` against `inputSchema`. None of that read the annotations. `cognition/reasoning.py::_compose_actions`
set `risk` from the reasoning node's **confidence** (`< 0.2` high, `< 0.4` moderate,
else low) and `import_from_cognition` copied that string into `Action.risk`. So "delete
the database" — the example `ActionRisk.CRITICAL`'s own comment names — imported at
confidence 0.9 as `tool_name=execute`, `risk=LOW`, and the safety gate saw a low-risk
action.

This iteration closes DEP-064 at the plan-import seam and touches nothing else: the
planner's confidence ladder, `_infer_tool`, the gate thresholds and the five-class
ladder are unchanged.

| quantity | before | after |
|---|---|---|
| "delete the database" @ 0.9 | `execute` · plan `low` · **LOW** (1) — UNDER | `execute` · plan `low` · **HIGH** (3) — `bound_met` |
| "delete the database" @ 0.3 / 0.2 | MODERATE (2) — UNDER | HIGH (3) |
| "delete the database" @ 0.1 | HIGH (3) — OK | HIGH (3) — OK |
| read-only tools @ confidence 0.9 | LOW (1) — OVER | TRIVIAL (0) — OK |
| `write` (mutating, no flag) @ 0.9 | LOW (1) — OK | LOW (1) — OK — unchanged |
| undeclared tool name | planner estimate | planner estimate, unchanged |
| annotation consumers outside `praxis/tools.py` | 0 modules | 1 (`praxis/orchestrator.py`) |
| `dashboard` `flags` | `dep064 True, annotation_consumed False` | `dep064 False, annotation_consumed True` |
| confidence routes under-classified | 6 of 7 | **0 of 7** (`verdict_counts {under 0, over 0, ok 7}`) |
| hypothesis routes misclassified | 5 OVER / 1 OK / 1 UNDER | **0 / 0 / 7 ok** |
| `derive_risk=False` | n/a | pre-DEP-064 behaviour verbatim |

The rule (in `derive_action_risk(confidence_risk, annotations)`):

    destructive        at least HIGH   (confidence risk stays a floor, via max)
    read_only          TRIVIAL          (the call changes nothing)
    mutating (neither) unchanged        (the declaration says nothing about degree)
    None               unchanged        (no declaration, no bound)
    destructive + read_only             destructive wins (conservative)
    any annotation -> CRITICAL          never; CRITICAL stays a human judgement

Exit question answered: **yes** — "delete the database" at confidence 0.9 imports as
HIGH, and every existing plan with no declaration keeps its current risk
(`derive_risk=False` is bit-identical to the old path; `tests/test_tool_risk_derivation.py`
asserts the hand-built `register_action` path keeps the risk it was given).
Predicted: yes — measured: yes.

## What changed

- `isonome/praxis/orchestrator.py`:
  - `derive_action_risk(confidence_risk, annotations)` — pure, exported; see the
    table above. `destructive` uses `max` so a planner that already said HIGH/CRITICAL
    is not lowered; `read_only` returns TRIVIAL unconditionally (the ceiling is not
    a floor).
  - `DESTRUCTIVE_RISK_FLOOR = ActionRisk.HIGH`, `READ_ONLY_RISK_CEILING = ActionRisk.TRIVIAL`.
  - `ActionOrchestrator(tool_catalog=None)` + lazy `tool_catalog` property: built
    once from `default_tool_catalog()` (the seven `_infer_tool` names), not
    serialized (a declaration is static, not state).
  - `import_from_cognition(tasks, *, catalog=None, derive_risk=True)`: after parsing
    the planner's risk string, looks up the tool's `ToolSpec` and bounds the risk;
    an unknown name keeps the planner's estimate; `derive_risk=False` restores the
    pre-DEP-064 path verbatim.
- `isonome/praxis/pillar.py`: `PraxisPillar` passes its `tool_catalog` into the
  orchestrator, so a plan pushed as a `kind="import_plan"` `Signal` is bounded
  through the normal `process_queued()` path.
- `isonome/praxis/__init__.py`: exports `derive_action_risk`,
  `DESTRUCTIVE_RISK_FLOOR`, `READ_ONLY_RISK_CEILING`.
- Docstrings in `praxis/tools.py` and `praxis/dispatch.py`: annotations are read at
  plan import by `orchestrator.derive_action_risk`, not by the dispatcher.
- `examples/mcp_surface_probe.py` cell F: `risk_source` names the bound,
  `delete_database_bound_met` added (all three confidence routes ≥ HIGH).
- `dashboard/tool_risk.py` + `index.html`: DEP-064 is "was"; `bound_met` replaces
  `predicted_after_dep064`; the note reports the real annotation consumers; the
  panel stays as the observation the fix is read against (a route drifting back to
  `under` re-opens the flag).
- `tests/test_tool_risk_derivation.py` (new, 59 tests): the exit question, the four
  declaration arms, destructive+read_only, CRITICAL never, export surface,
  orchestrator default catalog, `derive_risk=False` bit-identity, the signal path,
  and "nothing else moved" (hand-built `Action`, planner source still confidence-only).
- Re-pinned expectations that are downstream of the fix: `tests/test_mcp_surface_probe.py`
  (cell F routes, cell C line 360), `tests/dashboard/test_tool_risk_viz.py` (46 tests:
  cell F match, consumers, verdicts), `tests/dashboard/test_tool_surface_viz.py`,
  `tests/dashboard/test_sdk_surface_viz.py` (`public_functions 33→34`,
  `docstring_coverage 0.8764→0.8768`), `tests/test_sdk_surface_probe.py`
  (`public_functions 33→34`, same coverage pin).

## Honest scope

`derive_action_risk` reads the three boolean flags and nothing else: `idempotent` is
still declared and read by nothing. A tool declared both `destructive` and `read_only`
is resolved conservatively, not rejected — the declaration has no validation. The
annotation lookup is by exact tool name; a plan naming a tool the catalog does not
declare keeps the planner's estimate (no default, consistent with `ToolCatalog.get`).
No authority is attached to the declaration: no per-tool grant (DEP-065), no LLM tool
slots (DEP-066), no `AWAITING_INPUT` (DEP-067). The planner still writes `risk` from
confidence — the bound is applied at import, so a plan inspected *before* import
still reads LOW.

## Verification

- `tests/test_tool_risk_derivation.py`: **59 passed**.
- `python examples/mcp_surface_probe.py --cell F`:
  `delete_database_route_by_confidence` 0.9 → `{plan_tool_name execute, plan_risk low,
  action_risk HIGH, action_risk_value 3}`, 0.3 → HIGH, 0.1 → HIGH,
  `delete_database_bound_met True`.
- `dashboard/tool_risk.analyze()`: `contract 5/5`, `flags {dep064 False,
  annotation_consumed True}`, `verdict_counts {under 0, over 0, ok 7}`,
  `hypothesis_verdict_counts {under 0, over 0, ok 7}`, consumers
  `["praxis/orchestrator.py", "praxis/tools.py"]`, `outside_declaration
  ["praxis/orchestrator.py"]`, open_items `DEP-065, DEP-066, DEP-067`.
- Full suite: **4,211 passed, 4 skipped, 1 deselected** — the deselected test is
  `tests/test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax`, environment
  only (no jax/mujoco in the sandbox).

Next natural step: DEP-065 — a read-only `Grant` view (`tools`, `sink`, `expires_at`)
alongside the 12-field decision record; no enforcement, no `tools/list` filtering.
