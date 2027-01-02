# Iteration 070: TOOL RISK · ASSIGNED, NOT DECLARED — the dashboard panel for DEP-064

**Date**: 2027-01-02
**Status**: Complete (panel + twin + tests + docs; DEP-064 itself stays open by design)
**Role**: Frontend dashboard (cron role B)
**Depends on**: iteration-067 (DEP-062 P0 — the declaration, `ToolSpec.annotations`),
iteration-069 (DEP-068 P2 — validation reads `inputSchema`)
**Advances**: observation for DEP-064 — `dashboard/tool_risk.py`,
`dashboard/server.py` (`_tool_risk_state`, `_tool_risk_live`, `_tool_risk_state_for`,
`state["tool_risk"]`), `dashboard/index.html` (`tr-panel`, `renderToolRisk`),
`dashboard/README.md`, `tests/dashboard/test_tool_risk_viz.py` (46 tests).

## Summary

The tool declaration annotates all seven tools (`read_only` ×5, `write` mutating,
`execute` destructive — the `_infer_tool` catch-all). Nothing reads the annotations:
`cognition/reasoning.py::_compose_actions` sets `risk` from the reasoning node's
**confidence** (`< 0.2` high, `< 0.4` moderate, else low) and
`ActionOrchestrator.import_from_cognition` copies that string into `Action.risk`.
The most dangerous plan the ladder can name — "delete the database", `ActionRisk.CRITICAL`'s
own comment — is a `LOW` risk at confidence 0.9 because the planner was confident.

This iteration is the dashboard's read of that seam: a static twin of
`examples/mcp_surface_probe.py` cell `F` (the risk half) plus a live route through the
real reasoning engine at seven confidences. It changes no framework behaviour and
resolves no blocker — DEP-064 stays open; the panel is the observation
infrastructure its fix will be read against.

| quantity | measured |
|---|---|
| `ActionRisk` ladder | 5 classes TRIVIAL 0 → CRITICAL 4; CRITICAL comment = "Irreversible, catastrophic if wrong (e.g., delete database)" |
| planner rule (`_compose_actions`, AST) | default `low`; `conf < 0.2 → high`; `conf < 0.4 → moderate`; 2 confidence reads; 0 annotation refs |
| annotations declared | 7 tools · 5 read-only + idempotent · `write` mutating · `execute` destructive |
| annotation consumers outside `praxis/tools.py` | **0** modules (AST identifier scan of `isonome/**/*.py`) |
| `Action` | 12 fields, no annotation/hint field; `risk: ActionRisk` |
| "delete the database" @ 0.95 / 0.9 / 0.5 / 0.4 | tool `execute`, plan `low`, **LOW** (1) — verdict UNDER |
| "delete the database" @ 0.3 / 0.2 | tool `execute`, plan `moderate`, MODERATE (2) — verdict UNDER |
| "delete the database" @ 0.1 | tool `execute`, plan `high`, HIGH (3) — verdict OK |
| confidence routes under-classified | **6 of 7** |
| hypothesis routes @ 0.9 (one phrase per tool) | 7/7 tools reached, all → LOW: 5 read-only OVER, `write` OK, delete UNDER |
| live praxis pillar | catalog 7 · 1 destructive · 0 annotated actions · 0 under |
| contract | 5/5 (`static + route`) |
| flags | `dep064: True`, `annotation_consumed: False` |

Exit question (the panel's): can a host see, without changing a verdict, that the
declared annotations do not reach `Action.risk`? **Yes** — 6 of 7 confidence routes
score UNDER under DEP-064's own policy (destructive ⇒ ≥ HIGH, read-only ⇒ ≤ TRIVIAL)
and 0 modules outside the declaration read the annotations.

## What changed

- `dashboard/tool_risk.py` (new, 572 lines): `_risk_ladder` (source regex over
  `praxis/orchestrator.py`), `_planner_rule` (AST of `_compose_actions`: default
  literal + confidence comparisons + assigned risk literals + annotation identifiers),
  `_annotation_consumers` (identifier scan of `isonome/**/*.py`), `_annotation_map`
  (`default_tool_specs()`), `_action_shape` (`Action` fields + `ActionRisk`),
  `_route` (real `ReasoningNode` → `_compose_actions` → `import_from_cognition`),
  `_verdict` / `_counts`, `_measure` (7 confidences + 7 hypotheses), `_contract`
  (5 statements), `analyze(root)`.
- `dashboard/server.py`: `_TOOL_RISK_CACHE`, `_tool_risk_state()`,
  `_tool_risk_live(agent)` (reads the live pillar's `tool_catalog` annotations,
  read-only), `_tool_risk_state_for(agent)`; `tool_risk` is wired into
  `extract_agent_state` after `tool_surface`.
- `dashboard/index.html`: new panel **TOOL RISK · ASSIGNED, NOT DECLARED**
  (`tr-panel`, 12 summary cells, warning, flags, confidence table, hypothesis table,
  contract table, note) and `renderToolRisk(state)` called from the render loop.
  Written with plain `\u` escapes (the patch tool doubled them; fixed in place and
  `node --check` clean).
- `dashboard/README.md`: panel section before Context Plane.
- `tests/dashboard/test_tool_risk_viz.py` (new, 46 tests): matches cell F (risk classes,
  confidence routes for 0.9/0.3/0.1, annotations match cell I), static facts,
  measured routes + determinism, 11 contract-mutation cases, server wiring
  (cached, live, no-pillar, read-only), markup, headless node render, two
  regression renders (broken contract, missing block).

## Honest scope

The panel is an observation. It does not derive risk from annotations (DEP-064 stays
open), does not read the delegation gate (DEP-065 — cell F's other half), and its
"over" verdict on read-only tools is a policy reading (conservative, not unsafe).
The `annotation_consumers` scan is an identifier scan, not a dataflow analysis: a
dynamic `getattr(spec, "annotations")` would not be seen.

## Verification

- `tests/dashboard/test_tool_risk_viz.py`: **46 passed**.
- `tests/dashboard tests/test_sdk_surface_probe.py tests/test_cli_surface_probe.py`:
  **720 passed** (no pin movement: `dashboard/` is outside the SDK surface).
- `node --check` on the extracted `index.html` script: OK (209 KB).
- Live `extract_agent_state(LiveAgent().agent)["tool_risk"]`: `available True`,
  `contract 5/5`, `flags {dep064: True, annotation_consumed: False}`, live
  `{catalog_size 7, destructive_names ['execute'], annotated_actions 0,
  under_classified_actions 0}`.
- Rendered headless: badge `OPEN · RISK FROM CONFIDENCE` (`desc-badge desc-over`),
  `tr-under 6`, `tr-over 5`, `tr-del09 LOW · tool execute · annotated destructive → UNDER`,
  contract table 5 PASS.
