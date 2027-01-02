# Iteration 068: THE DISPATCHER — `tool_name` selects the callable; an unknown name is `-32602` and is not retried (DEP-063, P1)

**Date**: 2027-01-02
**Status**: Complete
**Role**: Improvement (cron role A, finished from a tree that already carried the change)
**Depends on**: direction 22 / topic 2.6 (`content/multi-agent/mcp-integration.md` §2.3, §2.10 P1,
rule R1); iteration-067 (DEP-062 P0 — the declaration)
**Advances**: DEP-063 → RESOLVED (P1 only). New module `isonome/praxis/dispatch.py`:
`ToolDispatcher` (`handler_for` / `resolve` / `dispatch` / `names` / `covers` / `catalog`)
+ `UnknownToolError` (`code = -32602`, `to_error()`); `execute_batch(executor_fn=None, *,
handlers=…)`; `PraxisPillar(handlers=…)`. No argument validation (DEP-068), no risk
derivation (DEP-064), no grant (DEP-065).

## Summary

Topic 2.6 measured that the framework has a runtime request (`Action`: description,
`tool_name: str`, untyped `params`) and — after iteration-067 — a **declaration** of seven
`ToolSpec`s, but the second half of that seam was missing: `tool_name` was **inert**.
`execute_batch(executor_fn)` took one callable for every action; `tool_name` had 3
references (2 in the execution log, 1 in the DAG/to_dict path) and **0 branch or lookup
sites**; two actions named `fetch` and `delete_database` ran through the same callable
(`runtime_distinct_handlers 1`); and the seven names come from `_infer_tool`'s substring
list, so "delete the database" routes to `execute`.

This iteration adds the dispatcher and only the dispatcher (roadmap P1):

| quantity | before | after |
|---|---|---|
| `tool_name` selects a callable | no (0 branch/lookup sites) | yes (`ToolDispatcher.handler_for`) |
| distinct callables for `fetch` + `write` in one batch | 1 | 2 |
| `execute_batch` signature | `(executor_fn, *, validator_fn, approve_fn)` | `(executor_fn=None, *, handlers=None, validator_fn, approve_fn)` |
| unknown `tool_name` | executed by the one executor | `UnknownToolError`, `code -32602`, `attempt 0`, not retried |
| retryability | every failure retried | `ExecutionResult.retryable`; unknown tool is `False` |
| report | — | `ExecutionReport.unknown_tool_failures`, per-entry `error_code` |
| legacy caller (`execute_batch(executor_fn)`) | 1 executor, 2 actions completed | **unchanged** (2 completed, 1 handler) |

Measured (`python examples/mcp_surface_probe.py --cell B`): `handler_map_parameters
["handlers"]`, `handler_map_routes {fetch: F, write: W}`, `handler_map_outputs_distinct
true`, `dispatcher_dispatch_calls 2`, `dispatcher_handler_names [fetch, write]`,
`unknown_tool_error_code -32602` / `_tool_name delete_database` / `_known [fetch, write]`,
`execute_batch_handlers_completed 2` / `_seen [fetch, write]` / `_distinct 2`,
`execute_batch_unknown_tool_failed 1` / `_counted 1` / `_attempt 0` / `_error_code -32602`
/ `_retried 0`, `execute_batch_fallback_completed 2`, and the legacy arm still reads
`runtime_distinct_handlers 1`.

Exit question answered: **yes** — two actions with different `tool_name` reach two
different callables, and the legacy single-executor caller is bit-identical (its two
actions still complete through one callable with `runtime_distinct_handlers 1`).
Predicted: yes — measured: yes.

## What changed

- `isonome/praxis/dispatch.py` (new, 163 lines):
  - `TOOL_NOT_FOUND_CODE = -32602` (JSON-RPC "Invalid params", the code MCP maps an
    unknown tool to).
  - `UnknownToolError(LookupError)` — `tool_name`, `known` (sorted tuple), `code -32602`,
    `to_error() → {code, message, data: {tool_name, known}}` so a host can lift it into a
    JSON-RPC error without parsing the string.
  - `ToolDispatcher(handlers, *, fallback=None, catalog=None)` — validates at construction
    (non-empty `str` keys, callable handlers, callable fallback; with a `catalog`, every
    handler key must be a declared name or it raises), `handler_for(name)` (handler →
    fallback → `UnknownToolError`), `resolve(action)` (reads only `.tool_name`), `dispatch`
    (resolves and calls **exactly once**), `names()` (sorted tuple), `has_fallback`,
    `catalog`, `covers`, `__len__`, `__contains__`, `__iter__`.
  - `Action` is a `TYPE_CHECKING` name only — no import of `orchestrator.py` at module
    scope, so there is no cycle.
- `isonome/praxis/orchestrator.py` (+55):
  - `execute_batch(executor_fn=None, *, handlers=None, validator_fn=None, approve_fn=None)`.
    With neither argument it raises `ValueError` (no silent no-op). It builds a
    `ToolDispatcher(handlers or {}, fallback=executor_fn)` once per batch; the legacy call
    shape is the dispatcher with an empty handler map and a fallback.
  - `_execute_single(action, dispatcher, …)` resolves the handler **before** the retry
    loop: an unknown name is a routing error, not a transient one, so it returns
    `ExecutionResult(success=False, error=str(exc), attempt=0, error_code=-32602,
    retryable=False)` without sleeping. The re-queue branch is gated on `result.retryable`.
  - `ExecutionResult.error_code` (0 = ordinary failure) and `ExecutionResult.retryable`
    (default `True`); `ExecutionReport.unknown_tool_failures`; per-entry log gains
    `error_code`.
- `isonome/praxis/pillar.py` (+31): `PraxisPillar(executor_fn=None, handlers=None)`.
  Construction validates through `ToolDispatcher` (a non-callable handler fails fast);
  `_run_execution_batch()` passes `handlers=self._handlers`; `execute_pending()` requires
  either wiring; `to_dict()` gains `has_handlers`.
- `isonome/praxis/__init__.py` (+8): exports `TOOL_NOT_FOUND_CODE`, `ToolDispatcher`,
  `UnknownToolError`.
- `examples/mcp_surface_probe.py`:
  - Cell B gets a **handler-map arm** (the two names through a dispatcher, the unknown-tool
    error object, `execute_batch(handlers=…)` with two callables, an unknown tool through a
    batch, and `handlers` + `executor_fn` as fallback), with the legacy arm kept verbatim.
  - `_wired_modules` now treats `praxis/dispatch.py` and importers of either module as the
    tool surface (a narrow module list would count dispatch as "new surface" forever).
- `tests/test_tool_dispatch.py` (new, 50 tests): routing, unknown tool (`code`, `known`,
  `to_error`, message), fallback, validation at construction, `execute_batch` with
  handlers / with unknown tool (attempt 0, no retry, no sleep, counted once) / with
  fallback / requiring one of the two, pillar handlers, scope boundary (no validation
  against the schema, `Action` still 12 fields, `dispatch.py` imports stdlib +
  `praxis.tools` only).
- `tests/test_mcp_surface_probe.py` (53, was 48) — the handler-map arm of cell B.
- `tests/test_sdk_surface_probe.py` count pins: `python_files 108→109`,
  `public_classes 239→241` (`ToolDispatcher`, `UnknownToolError`),
  `docstring_coverage 0.8745→0.8755`, wheel `file_count 112→113`; same pins in
  `tests/dashboard/test_sdk_surface_viz.py`.
- `dashboard/tool_surface.py` + `index.html` (the DEP-062 panel becomes the tool-surface
  panel): AST read of `dispatch.py`, a live dispatch twin (2 names → 2 callables, unknown
  `-32602`, unknown not retried, fallback arm, pillar-wired arm, `execute_batch` requires
  one of the two), an eighth contract statement `dispatch_routes_by_tool_name`, a
  `flags["dep063"]` regression flag, `p0_only` now expected `False` (a dispatcher exists),
  and `DEP-068 · argument validation against inputSchema` added to `open_items`.
  Contract **8/8**, `flags {dep062: false, dep063: false, p0_only: false}`,
  `tests/dashboard/test_tool_surface_viz.py` 52 tests.

## Verification

- `tests/test_tool_dispatch.py` 50 passed; `tests/test_mcp_surface_probe.py` 53 passed;
  `tests/test_tool_declaration.py` + `tests/test_sdk_surface_probe.py` green.
- `tests/dashboard` **537 passed** (tool surface 52).
- Full suite (excluding `tests/test_mjx_bridge.py`): **4,005 passed, 4 skipped, 1 failed** —
  `tests/test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax`, the known
  environment failure (mujoco is not installed, so the mujoco message is raised before the
  jax one). No deterministic failures introduced.
- `python examples/mcp_surface_probe.py --cell B` — the numbers quoted above.
- `python examples/sdk_surface_probe.py --cell A` — `python_files 109`,
  `public_classes 241`, `public_functions 32`, `docstring_coverage 0.8755`.
- `dashboard.tool_surface.analyze(Path('.'))` — `contract 8/8`, no failed statement.

## Scope boundary (explicitly not done)

- **No argument validation** — the dispatcher routes, it never reads
  `ToolSpec.input_schema`; a malformed `params` still reaches the handler. Registered as
  **DEP-068** (the second half of DEP-063's seam, deliberately left open).
- No risk derivation from annotations (DEP-064): `annotations` are declared, not read;
  `Action.risk` is still whatever the planner wrote.
- No per-tool grant (DEP-065); no `tools` slot on `LLMClient` (DEP-066); no
  `AWAITING_INPUT` state (DEP-067).
- No `mcp` package dependency — routing happens in-process.
- No removal of `executor_fn`: it remains the fallback and the only wiring most callers
  use.

## Open after this iteration

DEP-068 (validate `params` against `inputSchema` before the handler), DEP-064
(annotations → action risk), DEP-065 (per-tool grant), DEP-066 (LLM tool slots), DEP-067
(`AWAITING_INPUT`), DEP-061, DEP-053/055/056/057.

Next natural step: DEP-068 — the declaration already has the schema and the dispatcher
already has the name; resolving a handler is the place where a `params` check would sit
(currently `_execute_single` resolves then calls with no validation).
