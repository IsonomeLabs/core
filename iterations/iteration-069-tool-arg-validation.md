# Iteration 069: THE SCHEMA IS READ — `params` are validated against the declared `inputSchema` before the handler runs (DEP-068, P2)

**Date**: 2027-01-02
**Status**: Complete
**Role**: Improvement (cron role A, verified and landed from a tree that already carried the change)
**Depends on**: iteration-067 (DEP-062 P0 — the declaration, `ToolSpec.input_schema`),
iteration-068 (DEP-063 P1 — the dispatcher, `ToolDispatcher`, `UnknownToolError`)
**Advances**: DEP-068 → RESOLVED. `isonome/praxis/dispatch.py`: `validate_tool_args`,
`InvalidToolArgsError`, `ToolDispatcher.validate`, `ToolDispatcher(validate_args=)`;
`execute_batch(..., catalog=, validate_args=)`; `ExecutionResult.error_type`,
`ExecutionReport.invalid_args_failures`; `PraxisPillar(validate_args=)`.

## Summary

Iteration-067 declared seven `ToolSpec`s with a JSON schema; iteration-068 routed
`tool_name` to a handler. The seam between them was still open: the dispatcher read
`tool_name` and **never read `input_schema`** — a call with `params={}` or
`params={"nonsense": 1}` reached the handler exactly like a valid one. DEP-068 was
registered as the P2 follow-up in iteration-068 with the shape already fixed by the
declaration: `ToolArgs` requires `target`, forbids extra keys, and types six fields.

This iteration closes it and adds nothing else:

| quantity | before | after |
|---|---|---|
| `input_schema` read sites in `dispatch.py` | 0 | `ToolDispatcher.validate` reads `spec.input_schema` |
| missing `target` | reaches the handler | `InvalidToolArgsError`, `-32602`, `data.errors=[{loc:["target"], msg:"Field required", type:"missing"}]` |
| extra key / wrong type | reaches the handler | `-32602`, `extra_forbidden` / `type_error.string` |
| handler calls after 3 malformed calls | 3 | **0** (`handler_calls_after_invalids 0`) |
| retry behaviour | n/a | `retryable False`, `attempt 0`, `retried 0` — same params fail the same way |
| report | `unknown_tool_failures` | `invalid_args_failures` counted **apart** from `unknown_tool_failures` (same `-32602`, `error_type` discriminates) |
| no catalog (`execute_batch(handlers=…)`, legacy `executor_fn`) | untyped params | **unchanged** — no declaration, nothing to check |
| pillar default | untyped params | validates against its `tool_catalog`; `validate_args=False` restores untyped params |

Measured (`python examples/mcp_surface_probe.py --cell B`): `catalog_validation_active
True`, `valid_call_output F` / `valid_call_handler_calls 1`,
`invalid_missing_target_code -32602` / `_retryable False` / `_errors [{loc: ['target'],
msg: 'Field required', type: 'missing'}]`, `invalid_error_keys ['code','data','message']`,
`invalid_data_keys ['errors','tool_name']`, `invalid_extra_key_errors
{types:['extra_forbidden'], locs:[['nonsense']]}`, `invalid_wrong_type_errors
{types:['type_error.string']}`, `handler_calls_after_invalids 0`,
`all_seven_reject_missing_target True`, and the batch arm: `execute_batch_invalid_completed
1` / `_failed 1` / `_args_counted 1` / `_unknown_counted 0` / `_attempt 0` /
`_error_code -32602` / `_error_type invalid_args` / `_retried 0` / `_handler_calls 1`
(the one handler call is the valid action in the same batch).

Exit question answered: **yes** — the declared schema is now the contract at the call
site, enforced without coercion, and the negative path is cheaper than the positive one
(no handler call, no retry, no sleep). Predicted: yes — measured: yes.

## What changed

- `isonome/praxis/dispatch.py` (419 lines, was 163):
  - `INVALID_ARGS_CODE = -32602` (alias of `TOOL_NOT_FOUND_CODE` — both are JSON-RPC
    "Invalid params"; a host needs one branch, the `error_type` tells them apart).
  - `SUPPORTED_SCHEMA_KEYWORDS` / `IGNORED_SCHEMA_KEYWORDS` — the enforced subset is
    exactly what pydantic emits for `ToolArgs` (`type`, `properties`, `required`,
    `additionalProperties`, `items`, `enum`, `const`, `minimum`/`maximum`,
    `exclusive*`, `min*/max*` for strings and arrays). `default`, `description`,
    `examples`, `title` are read past, not enforced. A keyword outside the set is
    ignored rather than guessed at.
  - `_check_node` / `_err` (private) — recursive validator returning pydantic-shaped
    `{"loc": [...], "msg": ..., "type": ...}` errors. `bool` is **not** an `integer`
    or `number`; no coercion; nested objects/arrays recurse with the index/name in
    `loc`.
  - `validate_tool_args(params, schema) → list[dict]` — pure, public, the whole
    schema walk; `[]` means valid.
  - `InvalidToolArgsError(ValueError)` — `code -32602`, `kind "invalid_args"`,
    `retryable False`, `to_error() → {code, message, data: {tool_name, errors}}`.
  - `UnknownToolError.kind = "unknown_tool"` (same code, different kind).
  - `ToolDispatcher.validate(action)` — no-op when no catalog, when the name is not in
    the catalog (a fallback route), or when `validate_args=False`; otherwise raises
    `InvalidToolArgsError`. `dispatch()` = `resolve` → `validate` → handler, so a
    malformed call never reaches the handler. `validates_args` property.
- `isonome/praxis/orchestrator.py`:
  - `execute_batch(executor_fn=None, *, handlers=None, catalog=None, validate_args=True,
    validator_fn, approve_fn)` — the dispatcher is built once with the catalog;
    "no catalog" is the pre-DEP-068 behaviour exactly.
  - `ExecutionResult.error_type` (`"unknown_tool"` / `"invalid_args"` / `""`);
    `ExecutionReport.invalid_args_failures`. Every log entry carries `error_type`.
  - `_execute_single` validates **before** the retry loop: `attempt 0`, `retried 0`,
    `retryable False`, no sleep.
  - the report split: `error_code == -32602` → `invalid_args_failures` when
    `error_type == InvalidToolArgsError.kind`, else `unknown_tool_failures`.
- `isonome/praxis/pillar.py`: `PraxisPillar(validate_args=True)`; `execute_pending()`
  passes `catalog=self.tool_catalog if self._validate_args else None`. A pillar-wired
  action on a default tool name now needs `params={"target": ...}`; the pillar's own
  handlers in tests were updated accordingly.
- `isonome/praxis/__init__.py`: exports `INVALID_ARGS_CODE`, `InvalidToolArgsError`,
  `validate_tool_args`.
- `isonome/praxis/tools.py`: docstring only — the schema is generated here and enforced
  in `dispatch.py`, which reads `input_schema`, not `ToolArgs`. Declaration-only is
  preserved: 0 dispatch identifiers, no `mcp` import.
- `examples/mcp_surface_probe.py` cell B: +6 measured keys for the validation arm
  (valid call, three malformed shapes, handler calls, all-seven sweep, batch counting).
- `dashboard/tool_surface.py` + `index.html`: ninth contract statement
  `arguments_validated_against_schema`, `flags["dep068"]`, `VALIDATION` row, badge
  `9/9 HELD · P0+P1+P2`, open items 5 → 4 (DEP-064..067).
- `tests/test_tool_args_validation.py` (new, 565 lines, **58 tests**): the validator
  directly (types, bool-not-int, enum/const, bounds, lengths, items, nested, required,
  additionalProperties, non-coercion, keyword sets) and through the dispatcher / batch /
  pillar (handler not called, no retry, counted apart, legacy unchanged).
- Count pins: `tests/test_sdk_surface_probe.py` `public_classes 241→242`,
  `public_functions 32→33`, `docstring_coverage 0.8755→0.8764`;
  `tests/dashboard/test_sdk_surface_viz.py` the same three plus the rendered
  `classes`/`funcs` cells. `python_files` stays 109 (same module), wheel `113`.
- `tests/test_mcp_surface_probe.py` 53 → 59 tests; `tests/dashboard/test_tool_surface_viz.py`
  52 → 59.

## Verification

```
python -m pytest tests/test_tool_args_validation.py tests/test_tool_dispatch.py \
  tests/test_mcp_surface_probe.py tests/dashboard/test_tool_surface_viz.py \
  tests/test_sdk_surface_probe.py tests/dashboard/test_sdk_surface_viz.py -q
→ 293 passed
python -m pytest -q --deselect tests/test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax
→ 4076 passed, 4 skipped (1 deselected: env-only, mujoco/jax not installed)
python examples/sdk_surface_probe.py --cell A → python_files 109, public_classes 242,
  public_functions 33, documented_public 241, docstring_coverage 0.8764
python examples/mcp_surface_probe.py --cell B → catalog_validation_active True,
  handler_calls_after_invalids 0, all_seven_reject_missing_target True,
  execute_batch_invalid_args_counted 1 / unknown_tool 0 / attempt 0 / retried 0
dashboard.tool_surface.analyze(Path('.')) → contract 9/9, flags {}, open 4
ruff check isonome/praxis/dispatch.py tests/test_tool_args_validation.py → clean
mypy isonome/praxis/dispatch.py isonome/praxis/orchestrator.py → 1 pre-existing error
  (orchestrator.py:1114, present on HEAD as well); no new errors
```

## Not done / left open

- **DEP-064** annotations → action risk (the declaration's `readOnlyHint` /
  `destructiveHint` are still not read by `ActionRisk`).
- **DEP-065** per-tool grant — no scope object; the research (topic 5.1, social
  governance) says the transferable shape is a revocable, scope-attenuating grant
  `(grantor, grantee, scope, expiry, attenuation, revocation, accountability)`.
- **DEP-066** LLM tool slots; **DEP-067** `AWAITING_INPUT`.
- One shared schema for all seven tools: `ToolArgs` is emitted for every tool, so
  `target` is required on `analyze`, `write` and `execute` alike. Per-tool schemas
  are a declaration change, not a validator change.
- The validator enforces only `SUPPORTED_SCHEMA_KEYWORDS`; a schema using
  `anyOf`/`$ref`/`pattern` is ignored, not rejected. Deliberate: this is the subset
  pydantic emits today.

Next natural step: DEP-064 — derive `Action.risk` from the declared annotations rather
than the planner's confidence, using the same read-the-declaration pattern.
