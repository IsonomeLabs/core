# Iteration 067: THE DECLARATION — seven tools, one schema, and a `tools/list` view that validates nothing yet (DEP-062, P0)

**Date**: 2027-01-02
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: direction 22 / topic 2.6 (`content/multi-agent/mcp-integration.md` §2.2, §2.10 P0,
rules R0–R2)
**Advances**: DEP-062 → RESOLVED (P0 only). New module `isonome/praxis/tools.py`:
`ToolSpec` `{name, description, input_schema, annotations}` + `ToolCatalog` +
`tools_list()`; `PraxisPillar.tool_catalog` / `PraxisPillar.tools_list()`.
No dispatch, no validation, no risk derivation.

## Summary

Topic 2.6 measured that isonome has a runtime request (`Action`: a description, a
bare `tool_name: str`, an untyped `params: dict`) and no **declaration** — nothing
in the package can answer "what are this tool's parameters and their types?" and
nothing can check `arguments` before a call. 0 of 13 candidate registry names, 0
JSON-Schema call sites, 0 Tool classes.

This iteration adds the declaration and only the declaration (roadmap P0):

| quantity | before | after |
|---|---|---|
| tool declarations | 0 | 7 (`analyze execute fetch report search validate write`) |
| `tools/list` rows | none | 7, sorted by name, `{name, description, inputSchema, annotations}` |
| input schema | `params: dict[str, Any]` | `ToolArgs.model_json_schema()`, 6 typed properties, 1 required (`target`), `additionalProperties: false`, no pydantic `title`s |
| annotations | none | `read_only` / `destructive` / `idempotent` per tool |
| `execute` annotations | — | `destructive` (it is `_infer_tool`'s catch-all) |
| declaration digest | none | sha256 over the canonical wire dict, per spec |
| registry names in the legacy arm | 0 of 13 | 0 of 13 (unchanged) |
| `Action` fields | 12 | 12 (unchanged) |

Measured (`python examples/mcp_surface_probe.py --cell I`): `tool_count 7`,
`sorted_by_name true`, `row_keys [annotations, description, inputSchema, name]`,
`schema_properties [dry_run, payload, retries, tags, target, timeout_s]`,
`schema_required [target]`, `schema_property_types {dry_run boolean, payload
object, retries integer, tags array, target string, timeout_s number}`,
`schema_additional_properties false`, `schema_has_title false`, `schema_chars 621`,
`annotations_by_tool` (5 read-only+idempotent, `write` mutating, `execute`
destructive), `digests_distinct true`, `digests_stable true`,
`from_dict_round_trip_digest_equals true`, `vocabulary_equals_infer_tool_literals
true`, `every_name_reachable true`, `unknown_name_lookup_is_none true`,
`delete_database_listed false`, `default_specs_build_ms 1.98`,
`payload_chars 6039` → `estimated_tokens_char_div_4 1510` (215.7/tool) vs the hand
estimate in cell H `1129` (161.3/tool), `schema_utilization_after_one_list
0.0118`, `action_still_twelve_fields true`, `action_still_has_no_schema_field
true`.

Exit question answered: `tools/list` returns a valid `{name, description,
inputSchema}` for **7/7** names `_infer_tool` can emit (the vocabulary is read
from `reasoning.py` and compared to `DEFAULT_TOOL_NAMES` in the probe, not
hard-coded on both sides). Predicted: yes — measured: yes.

## What changed

- `isonome/praxis/tools.py` (new, ~400 lines):
  - `ToolArgs(BaseModel)` — `target: str` (required), `payload: dict`,
    `timeout_s: float`, `dry_run: bool`, `retries: int` (0..5), `tags: list[str]`,
    `extra="forbid"`. The six properties the topic-2.6 context-tax cell sized by
    hand, so the generated schema can be compared with the estimate.
  - `ToolAnnotations(read_only, destructive, idempotent)` — frozen, `to_dict` /
    `from_dict`.
  - `ToolSpec(name, description, input_schema, annotations)` — frozen, name
    grammar `[A-Za-z0-9_-]{1,128}`, description required, `from_args_model`,
    `to_dict` (camelCase `inputSchema`, deep-copied so a consumer cannot mutate
    the shared schema), `from_dict`, `digest` (sha256 of the canonical wire
    dict), `with_description`.
  - `ToolCatalog` — `register` (duplicate raises), `get` (unknown → `None`,
    never a default), `names`, `specs`, `tools_list`, `digests`.
  - `default_tool_specs()` / `default_tool_catalog()` / `tools_list()` — the
    seven names, sorted.
- `isonome/praxis/pillar.py` (+26): `PraxisPillar(tool_catalog=None)`,
  `tool_catalog` property (built once per pillar on first access, **not**
  serialized), `tools_list()`. Works before `initialize()`.
- `isonome/praxis/__init__.py` (+18): exports `ToolSpec`, `ToolArgs`,
  `ToolAnnotations`, `ToolCatalog`, `DEFAULT_TOOL_NAMES`, `default_tool_specs`,
  `default_tool_catalog`, `tools_list`.
- `examples/mcp_surface_probe.py`:
  - New **cell I** — the `tools/list` view, its shape, digests, vocabulary
    equality with `_infer_tool`, payload size vs cell H.
  - Cell A gains a **legacy arm** (modules that neither are `tools.py` nor import
    it): `registry_name_hits_legacy {}`, `json_schema_call_sites_legacy 0`,
    `tool_classes_legacy []` — the topic-2.6 numbers still hold for the package
    as it was, and `wired_modules` names the 3 files that changed.
  - Cell D gains the same three arms (whole package / legacy / code-only with
    docstrings stripped).
- `tests/test_tool_declaration.py` (new, 62 tests) — args model, annotations,
  spec shape, digest, catalog, defaults, pillar exposure, scope boundary
  (module imports only `__future__ copy hashlib json re collections.abc
  dataclasses typing pydantic`; no dispatch symbol named; `Action` still 12
  fields; listing changes nothing observable).
- `tests/test_mcp_surface_probe.py` (48 tests, was 35) — cell A legacy arm, cell
  I.

## Consequence outside the module (count pins moved)

`praxis/tools.py` is the first new module in `isonome/` since iteration-066, so
the SDK-surface probe's absolute counts moved one file:

| pin | before | after |
|---|---|---|
| `python_files` | 107 | 108 |
| `public_classes` | 235 | 239 (+ToolArgs, ToolAnnotations, ToolSpec, ToolCatalog) |
| `public_functions` | 29 | 32 (+default_tool_specs, default_tool_catalog, tools_list) |
| `docstring_coverage` | 0.8712 | 0.8745 |
| wheel `file_count` | 111 | 112 |

The sdk interop cell (F) counted protocol tokens over raw source text, so the
word "MCP" in the new module's docstring flipped `package_speaks_wire_protocol`
to `true` with zero code hits. Fixed in the cell, not by hiding the docstring:
it now counts **code only** (docstrings and comments stripped) and reports prose
separately (`protocol_token_prose_only {mcp: [isonome/praxis/tools.py]}`). A
prose mention of a protocol is a note; an implementation is code.

`tests/dashboard/test_arbitration_viz.py` asserted `praxis@pillar.py:409` — a
literal line number — and went red when +26 lines landed in `pillar.py`. Both
writer assertions now pin pillar + order and match the line with
`praxis@pillar\.py:\d+`, so a line shift is not a test failure.

## Verification

- `tests/test_tool_declaration.py` 62 passed; `tests/test_mcp_surface_probe.py`
  48 passed; `tests/dashboard/test_arbitration_viz.py`,
  `tests/dashboard/test_sdk_surface_viz.py`, `tests/test_sdk_surface_probe.py`
  green after the pin updates.
- Full suite (excluding the two env-only files that need mujoco/jax):
  **3,888 passed, 4 skipped, 2 failed** — `tests/test_cli_surface_probe.py`
  `TestNpx::test_help_is_the_cheap_path` and `test_torch_import_dominates_startup`,
  both timing arms that pass when run alone (42 s, `2 passed`); they flake under
  full-suite load (same class of flake as the topic-2.6 timing pitfall). The only
  deterministic failures in the whole tree are
  `tests/test_mjx_bridge.py` and
  `tests/test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax`
  (environment: mujoco not installed, the mujoco message is raised before the
  jax one).
- `python examples/mcp_surface_probe.py --json` — 9 cells, ~8 s, read-only
  except `praxis/tools.py` having been added.

## Scope boundary (explicitly not done)

- No dispatch, no handler map, no argument validation (DEP-063). `tools_list()`
  returns dicts and never calls.
- No risk derivation from annotations (DEP-064) — the planner's confidence
  ladder is untouched; `execute` is *declared* destructive so that when P2 lands,
  the catch-all name every unclassified plan lands on is the conservative one.
- No grant, no per-tool authority (DEP-065); no `tools` slot on `LLMClient`
  (DEP-066); no `AWAITING_INPUT` state (DEP-067).
- No `mcp` package dependency.

## Open after this iteration

DEP-063 (dispatcher), DEP-064 (annotations → risk), DEP-065 (per-tool grant),
DEP-066 (LLM tool slots), DEP-067 (`AWAITING_INPUT`), DEP-061 (estimator floor),
plus the earlier DEP-053/055/056/057.

Next natural step: DEP-063 — optional `handlers` map on `execute_batch`, unknown
tool → error; the single `executor_fn` remains the default. The declaration now
gives it a `name` to look up and (later) an `inputSchema` to validate against.
