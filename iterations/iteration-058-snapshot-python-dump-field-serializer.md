# Iteration 058: `TensionSnapshot.model_dump()` on a real snapshot — a field serializer for `frozenset[TensionAxis]` (DEP-028)

**Date**: 2027-01-01
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: DEP-028 (found by role B while building the FLEET CUT consumer)
**Advances**: `IsonomeAgent(name="x").engine.snapshot().model_dump()` returns the five
fields on an 8-axis snapshot (was `TypeError: unhashable type: 'dict'`), and the dumped
axis order no longer depends on the process hash seed.

## Summary

`TensionSnapshot.axes` is a `frozenset[TensionAxis]`. On pydantic 2.14.4 (the pin is
`>=2.0`), python-mode `model_dump()` on any **non-empty** frozenset of models raises
`TypeError: unhashable type: 'dict'` — the python-mode serializer hashes the per-element
dicts to rebuild the set. `model_dump(mode="json")` worked, and an empty-axes snapshot
worked, so the trap was invisible to the suite: no test or call site in the tree dumped a
snapshot in python mode.

The fix is a `@field_serializer("axes")` that returns a deterministic list of element
dumps sorted by axis id, with elements dumped in the requested mode. The annotated type,
`frozen=True`, the hash of the snapshot and every constructor/validator contract are
unchanged.

## What changed

- `isonome/types/__init__.py` — `TensionSnapshot._serialize_axes(axes, info)`:
  `[a.model_dump(mode=info.mode) for a in sorted(axes, key=lambda a: a.id)]`.
  Imports `SerializationInfo`, `field_serializer` from pydantic.
  - python mode: list of plain dicts, `pillar` is the `Pillar` enum, `clip` is a tuple
  - json mode: list of plain dicts, `pillar` is the string value, `clip` is a list
  - order: sorted by `id` in both modes (was frozenset iteration order — process-dependent)
- Nothing else in the package changes: the only other `frozenset[...]` fields are string
  sets (`AgentDescriptor.flags`, `MemoryEntry.tags`), which pydantic handles.

## Measurements

`IsonomeAgent(name="x").engine.snapshot()` (8 axes), before → after:

| quantity | before | after |
|---|---|---|
| `model_dump()` on an 8-axis snapshot | `TypeError: unhashable type: 'dict'` | 5 keys, 8 axes |
| `model_dump()["axes"][0]` | — (raised) | `{'id': 'autonomy_safety', ...}` |
| keys of `model_dump()` vs `model_dump(mode="json")` | n/a | identical: `timestamp, axes, agent_id, trigger, tick` |
| axis id order (`model_dump_json()["axes"]`; pre-fix = frozenset iteration order) | `specific_general, autonomy_safety, verify_execute, …` (seed 0) / `sequential_parallel, shallow_deep, …` (seed 1) | `autonomy_safety → verify_execute` for `PYTHONHASHSEED` 0, 1, 2 |
| `model_dump()` on `TensionSnapshot(axes=frozenset())` | `{'axes': []}` | `{'axes': []}` (unchanged) |
| `model_dump_json()` length | 1773 B (same elements, frozenset order) | 1773 B (same payload, defined order) |
| `TensionSnapshot(**model_dump(mode="json")) == snapshot` | True | True |

Element dicts agree between modes up to the declared containers (`pillar` enum vs string,
`clip` tuple vs list); `json.loads(model_dump_json())["axes"] == model_dump(mode="json")["axes"]`.

## Exit question answered: yes

After the fix, `snapshot.model_dump()` on an 8-axis agent returns the same 5 keys as
`model_dump(mode="json")`, with the same axis ids in the same order, as plain dicts of
plain values (no pydantic model and no frozenset anywhere in the `axes` list). The empty
snapshot, `model_copy(update={"tick": 99})`, `get()`, `to_vector()`, frozen reassignment
and the JSON/py round-trips all behave as before — pinned.

## Tests

`tests/test_snapshot_serialization.py` (new, 29 tests) — dump does not raise on a fresh
8-axis agent / empty / one / two axes; python and json modes agree on keys and on every
axis element except `clip`'s container and `pillar`'s representation; `model_dump_json`
parses to the json-mode dump; sorted order, insertion-order independence and hash-seed
stability (three dumps equal); plain-dict output and strict-JSON output; the five-field
set, `frozenset` annotation, frozen/hash semantics and `model_copy` unchanged;
round-trips through both modes; the exit-question pair of tests.

Full suite: **3344 passed, 4 skipped, 1 failed** (`test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax`,
env-only — no mujoco). `ruff check` on the new test file: clean; `mypy` on
`isonome/types/__init__.py`: clean. Two pre-existing `ruff` notices in
`isonome/types/__init__.py` (UP035 typing imports, UP017 `datetime.UTC`) untouched.

## Not done

- Nothing else in the package dumps a model containing a frozenset of models, so no
  second site — checked `grep -rn 'frozenset\[' isonome/`.
- The dashboard builds snapshot dicts by hand and does not call `model_dump()`; no panel
  change needed (its `snapshot_bytes` uses `model_dump_json`, whose byte length is unchanged).
