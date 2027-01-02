"""Probe: who owns a cached certification once it is stale (direction 14).

Direction 14 asked an institutional question, not a measurement: on disagreement
between a cached snapshot's ``success_rate`` and the live calibrator's measured
accuracy, does the framework **refresh** (re-run calibration), **pin** (refuse to
promote until reviewed), or only **report**?  The direction also said a direction
is only worth probing "if a monitor (anytime-valid, per Farran 2026) is built
first".  This probe builds that monitor (a mixture e-process over the claim's
own outcome stream) and then measures what each owner could actually do.

The probe is read-only.  Four cells:

* A — claim: what a certified snapshot says, what it carries, where its
  evidence lives, and who (if anyone) reads it;
* B — disagreement: the direction-12 stream (400 outcomes at measured 0.70)
  against a snapshot that still says 0.994 certified — the gap over time and
  whether anything in the framework moves;
* C — monitor: a mixture e-process testing H0 "p >= p0" for p0 = 0.994 (the
  point claim) and p0 = 0.99 (the certifier's contract).  Null calibration
  (Ville bound), the repeated-fixed-test failure mode it replaces, and
  detection delay against a 200-outcome window comparator;
* D — owner: the write path (who can refresh), the read path (who can pin,
  and with what fields), and the report path (what a lookup prints).  Since
  DEP-070 the pin channel is measured through the real CLI on a temp cache:
  fresh under ``--max-age``, backdated 24 h (refuse / ``--allow-stale``),
  and with no bound.

Run: ``python examples/stale_cert_probe.py`` (~6 s, read-only).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import logging
import math
import pathlib
import re
import tempfile
import time
from typing import Any

import numpy as np

from isonome.cognition.reasoning import ConfidenceCalibrator
from isonome.praxis.calibration_cache import (
    CacheKey,
    CalibrationCache,
    CertifiedPolicyPackage,
)

REPO = pathlib.Path(__file__).resolve().parents[1]
P0_CLAIM = 0.994  # the snapshot's reported success_rate (DEP-058 certified run)
P0_CONTRACT = 0.99  # CalibrationConfig.success_rate_threshold default
ALPHA = 0.05  # anytime-valid false-alarm budget
ALTS = (0.40, 0.55, 0.70, 0.85, 0.93, 0.97)  # e-process mixture alternatives
WINDOW = 200  # the calibrator's prediction window
GAP = 0.05  # window comparator: alarm when mean < p0 - GAP
KEY = CacheKey(topology_hash="a" * 64, task_type="reach", vla_version="openvla-test")

OWNER_TOKENS = (
    "owner",
    "pin",
    "lock",
    "hold",
    "freeze",
    "review",
    "deprecat",
    "expire",
    "expiry",
    "max_age",
    "stale",
    "revok",
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _package(
    success_rate: float = P0_CLAIM, certified: bool = True
) -> CertifiedPolicyPackage:
    """A package shaped like the one the calibration pipeline writes."""
    return CertifiedPolicyPackage(
        manifest={
            "topology_hash": KEY.topology_hash,
            "task_type": KEY.task_type,
            "vla_version": KEY.vla_version,
            "certified": certified,
            "success_rate": success_rate,
            "iterations": 2,
        },
        sim_metrics={
            "validation": {
                "episodes": 1000,
                "successes": round(success_rate * 1000),
                "success_rate": success_rate,
                "certified": certified,
                "threshold": P0_CONTRACT,
            },
            "lighting": {},
        },
        policy_package_path="pkg.zip",
    )


def _cache(tmp: pathlib.Path) -> tuple[CalibrationCache, pathlib.Path]:
    cache = CalibrationCache(root_dir=tmp / "cache")
    cache.put(KEY, _package(), source="stale_cert_probe")
    return cache, tmp / "cache"


def _tree_hash(root: pathlib.Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _py_files() -> list[pathlib.Path]:
    return sorted((REPO / "isonome").rglob("*.py"))


def _importers(module_fragment: str) -> list[str]:
    """Modules under isonome/ that import ``module_fragment`` (AST, not grep)."""
    out: list[str] = []
    for path in _py_files():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        hit = False
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and module_fragment in node.module
                or isinstance(node, ast.Import)
                and any(module_fragment in a.name for a in node.names)
            ):
                hit = True
        if hit:
            out.append(str(path.relative_to(REPO)))
    return out


def _option_names(func_name: str) -> list[str]:
    """The long option names of one CLI command, read from cli.py's AST."""
    tree = ast.parse((REPO / "isonome" / "cli.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            names: list[str] = []
            for default in node.args.defaults:
                if isinstance(default, ast.Call):
                    for arg in default.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            names.append(arg.value)
            return names
    return []


def _command_names() -> list[str]:
    tree = ast.parse((REPO / "isonome" / "cli.py").read_text(encoding="utf-8"))
    cmds: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == "command"
                ):
                    if dec.args and isinstance(dec.args[0], ast.Constant):
                        cmds.append(str(dec.args[0].value))
                    else:
                        cmds.append(node.name.lstrip("_"))
    return sorted(set(cmds))


# ---------------------------------------------------------------------------
# A — the claim
# ---------------------------------------------------------------------------


def claim_cell() -> dict[str, Any]:
    tmp = pathlib.Path(tempfile.mkdtemp())
    cache, _root = _cache(tmp)
    entry_dir = cache._entry_dir(KEY, "public")
    meta = json.loads((entry_dir / "meta.json").read_text(encoding="utf-8"))
    got = cache.get(KEY)
    assert got is not None
    hist = cache.history(KEY)
    manifest = got.manifest

    field_names = sorted(set(meta.keys()) | set(manifest.keys()))
    owner_matches = [
        f for f in field_names if any(t in f.lower() for t in OWNER_TOKENS)
    ]

    # where the evidence (episodes / successes) lives vs where the claim lives
    claim_keys = sorted(manifest.keys())
    evidence_keys = sorted(got.sim_metrics.get("validation", {}).keys())
    claim_carries_episodes = any(
        k in manifest for k in ("episodes", "successes", "n", "samples")
    )

    # who reads the claim: modules whose source reads manifest["success_rate"]
    # (the cache module itself is the writer that records it in history.jsonl)
    claim_readers: list[str] = []
    claim_re = re.compile(r"""manifest(?:\.get\(|\[)\s*["']success_rate["']""")
    for path in _py_files():
        if path.name == "calibration_cache.py":
            continue
        text = path.read_text(encoding="utf-8")
        if claim_re.search(text):
            claim_readers.append(str(path.relative_to(REPO)))

    # who reads the evidence (sim_metrics) outside the writer and the exporter
    evidence_readers: list[str] = []
    for path in _py_files():
        if path.name in ("calibration_cache.py", "pipeline.py", "exporter.py"):
            continue
        if "sim_metrics" in path.read_text(encoding="utf-8"):
            evidence_readers.append(str(path.relative_to(REPO)))

    praxis_importers = _importers("praxis.calibration_cache")

    return {
        "manifest_keys": claim_keys,
        "claim_fields": {
            "certified": manifest["certified"],
            "success_rate": manifest["success_rate"],
            "iterations": manifest["iterations"],
        },
        "claim_carries_episodes": claim_carries_episodes,
        "evidence_location": "sim_metrics.validation",
        "evidence_keys": evidence_keys,
        "evidence_readers": evidence_readers,
        "evidence_episodes": got.sim_metrics["validation"]["episodes"],
        "evidence_successes": got.sim_metrics["validation"]["successes"],
        "meta_keys": sorted(meta.keys()),
        "meta_created_at_present": "created_at" in meta,
        "snapshot_has_age_field": any(
            "age" in k.lower() for k in claim_keys + sorted(meta.keys())
        ),
        "snapshot_has_revision": int(meta.get("revision", 0)),
        "history_lines": len(hist),
        "history_keys": sorted(hist[0].keys()) if hist else [],
        "owner_field_matches": owner_matches,
        "claim_readers": claim_readers,
        "claim_reader_count": len(claim_readers),
        "cache_importers": praxis_importers,
        "calibrator_importers": _importers("cognition.reasoning"),
    }


# ---------------------------------------------------------------------------
# B — the disagreement
# ---------------------------------------------------------------------------


def _feed(cal: ConfidenceCalibrator, n: int, accuracy: float = 0.70) -> None:
    """Feed ``n`` outcomes at predicted 0.9 with the given accuracy."""
    for i in range(n):
        cal.record(0.9, (i % 10) < round(accuracy * 10))


def disagreement_cell() -> dict[str, Any]:
    tmp = pathlib.Path(tempfile.mkdtemp())
    cache, root = _cache(tmp)
    before = _tree_hash(root)
    cal = ConfidenceCalibrator(num_bins=10, window_size=WINDOW)
    checkpoints = (10, 25, 50, 100, 200, 400)
    rows: dict[str, Any] = {}
    for n in checkpoints:
        _feed(cal, n - cal.total_predictions, accuracy=0.70)
        snaps = list(cal._predictions)[-WINDOW:]
        window_acc = sum(1 for _, ok in snaps if ok) / len(snaps)
        pkg = cache.get(KEY)
        claim = pkg.manifest["success_rate"] if pkg else None
        state = cal.calibration_state(window=True)
        rows[str(n)] = {
            "claim": claim,
            "window_accuracy": round(window_acc, 6),
            "gap": round(claim - window_acc, 6) if claim is not None else None,
            "window_ece": round(state["ece"], 6),
            "window_bias": round(state["bias"], 6),
            "overconfident": state["overconfident"],
            "lifetime_ece": round(cal.compute_ece(), 6),
            "n_eff": state["n_eff"],
        }
    after = _tree_hash(root)
    pkg_after = cache.get(KEY)
    return {
        "stream": {
            "outcomes": 400,
            "predicted_confidence": 0.9,
            "measured_accuracy": 0.70,
        },
        "rows": rows,
        "snapshot_success_rate_after": pkg_after.manifest["success_rate"]
        if pkg_after
        else None,
        "snapshot_certified_after": pkg_after.manifest["certified"]
        if pkg_after
        else None,
        "snapshot_revision_after": cache.latest_revision(KEY),
        "cache_bytes_changed": before != after,
        "final_gap": rows["400"]["gap"],
        "final_window_accuracy": rows["400"]["window_accuracy"],
        "final_window_ece": rows["400"]["window_ece"],
        "final_n_eff": rows["400"]["n_eff"],
    }


# ---------------------------------------------------------------------------
# C — the anytime-valid monitor (mixture e-process)
# ---------------------------------------------------------------------------


def _log_e(s: np.ndarray, n: np.ndarray, p0: float) -> np.ndarray:
    """Log mixture e-value for H0: p = p0 vs alternatives ``ALTS`` (all < p0).

    Each fixed-alternative LR is a nonnegative martingale at p = p0 and a
    supermartingale for every p > p0, so the mixture does too: Ville's
    inequality gives P(ever alarm | H0) <= alpha at threshold 1/alpha,
    uniformly over an unbounded horizon.
    """
    terms = np.stack(
        [
            s * math.log(q / p0) + (n - s) * math.log((1.0 - q) / (1.0 - p0))
            for q in ALTS
        ],
        axis=0,
    )
    m = terms.max(axis=0)
    return m + np.log(np.exp(terms - m).mean(axis=0))


def _null_false_alarm(runs: int, horizon: int, p0: float, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    thresh = math.log(1.0 / ALPHA)
    n = np.arange(1, horizon + 1, dtype=float)
    ever = 0
    maxes: list[np.ndarray] = []
    chunk = 250
    for start in range(0, runs, chunk):
        r = min(chunk, runs - start)
        xs = (rng.random((r, horizon)) < p0).astype(float)
        s = np.cumsum(xs, axis=1)
        log_e = _log_e(s, n, p0)
        mx = log_e.max(axis=1)
        ever += int((mx >= thresh).sum())
        maxes.append(mx)
    return {
        "runs": runs,
        "horizon": horizon,
        "ever_alarm_rate": ever / runs,
        "mean_max_log_e": float(np.concatenate(maxes).mean()),
    }


def _fixed_test_false_alarm(
    runs: int, horizon: int, p0: float, seed: int
) -> dict[str, Any]:
    """The trap: one-sided z-test at alpha=0.05 re-run after every outcome."""
    rng = np.random.default_rng(seed)
    z_crit = -1.6448536269514722
    n = np.arange(1, horizon + 1, dtype=float)
    ever = 0
    final = 0
    chunk = 250
    for start in range(0, runs, chunk):
        r = min(chunk, runs - start)
        xs = (rng.random((r, horizon)) < p0).astype(float)
        s = np.cumsum(xs, axis=1)
        z = (s - n * p0) / np.sqrt(n * p0 * (1.0 - p0))
        ever += int((z.min(axis=1) <= z_crit).sum())
        final += int((z[:, -1] <= z_crit).sum())
    return {"ever_alarm_rate": ever / runs, "single_final_test_rate": final / runs}


def _delay_table(
    p0: float, seed: int, runs: int = 200, horizon: int = 3000
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    thresh = math.log(1.0 / ALPHA)
    n = np.arange(1, horizon + 1, dtype=float)
    out: dict[str, Any] = {}
    for p_true in (0.97, 0.95, 0.90, 0.85, 0.70):
        xs = (rng.random((runs, horizon)) < p_true).astype(float)
        s = np.cumsum(xs, axis=1)
        log_e = _log_e(s, n, p0)
        hit = log_e >= thresh
        ever = hit.any(axis=1)
        first = np.where(ever, hit.argmax(axis=1) + 1, 0)
        e_delays = first[ever]
        # window comparator: rolling mean over WINDOW outcomes below p0 - GAP
        c = np.concatenate([np.zeros((runs, 1)), s], axis=1)
        roll = (c[:, WINDOW:] - c[:, :-WINDOW]) / WINDOW
        w_hit = roll <= p0 - GAP
        w_ever = w_hit.any(axis=1)
        w_first = np.where(w_ever, w_hit.argmax(axis=1) + WINDOW, 0)
        w_delays = w_first[w_ever]
        out[f"{p_true:.2f}"] = {
            "e_alarm_rate": round(float(ever.mean()), 4),
            "e_median": int(np.median(e_delays)) if len(e_delays) else None,
            "e_p90": int(np.percentile(e_delays, 90)) if len(e_delays) else None,
            "window_alarm_rate": round(float(w_ever.mean()), 4),
            "window_median": int(np.median(w_delays)) if len(w_delays) else None,
        }
    return out


def _stream_evidence(p0: float, successes: int, n: int) -> dict[str, float]:
    s = np.array([float(successes)])
    nn = np.array([float(n)])
    log_e = float(np.asarray(_log_e(s, nn, p0)).reshape(-1)[0])
    return {
        "log10_e": round(log_e / math.log(10.0), 3),
        "alarmed": bool(log_e >= math.log(1.0 / ALPHA)),
    }


def monitor_cell() -> dict[str, Any]:
    null_claim = _null_false_alarm(1000, 2000, P0_CLAIM, seed=11)
    null_contract = _null_false_alarm(1000, 2000, P0_CONTRACT, seed=12)
    fixed = _fixed_test_false_alarm(600, 2000, P0_CLAIM, seed=13)
    return {
        "alpha": ALPHA,
        "threshold_e": 1.0 / ALPHA,
        "p0_claim": P0_CLAIM,
        "p0_contract": P0_CONTRACT,
        "alternative_grid": list(ALTS),
        "null_claim": null_claim,
        "null_contract": null_contract,
        "ville_bound": ALPHA,
        "repeated_fixed_test": fixed,
        "delay_claim_p0": _delay_table(P0_CLAIM, seed=21),
        "delay_contract_p0": _delay_table(P0_CONTRACT, seed=22),
        "drift_0.70_at_400_claim": _stream_evidence(P0_CLAIM, 280, 400),
        "drift_0.70_at_400_contract": _stream_evidence(P0_CONTRACT, 280, 400),
        "drift_0.95_at_400_claim": _stream_evidence(P0_CLAIM, 380, 400),
        "drift_0.95_at_400_contract": _stream_evidence(P0_CONTRACT, 380, 400),
    }


# ---------------------------------------------------------------------------
# D — the owner
# ---------------------------------------------------------------------------


def _urdf(tmp: pathlib.Path) -> pathlib.Path:
    path = tmp / "robot.urdf"
    path.write_text(
        """<?xml version="1.0"?>
<robot name="test">
  <link name="base"/><link name="upper"/><link name="lower"/>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="upper"/>
    <limit lower="-3.14" upper="3.14"/>
  </joint>
  <joint name="elbow" type="revolute">
    <parent link="upper"/><child link="lower"/>
    <limit lower="-1.57" upper="1.57"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )
    return path


def _call_sites(attr: str) -> list[str]:
    """Call sites of ``cache.<attr>(`` in the modules that import the praxis cache."""
    sites: list[str] = []
    pat = re.compile(rf"(?:\._?cache|cache)\.{attr}\(")
    for rel in _importers("praxis.calibration_cache"):
        if rel.endswith("calibration_cache.py"):
            continue
        path = REPO / rel
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pat.search(line):
                sites.append(f"{rel}:{i}")
    return sites


def _put_sites() -> list[str]:
    return _call_sites("put")


def _get_sites() -> list[str]:
    return _call_sites("get")


def _refresh_cost() -> dict[str, Any]:
    """Wall time of one real ``CalibrationPipeline.run`` that caches an artifact."""
    from isonome.praxis.calibration.config import CalibrationConfig
    from isonome.praxis.calibration.pipeline import CalibrationPipeline

    tmp = pathlib.Path(tempfile.mkdtemp())
    config = CalibrationConfig(
        task_type="reach",
        vla_version="openvla-test",
        output_dir=tmp / "cal",
        cache_namespace="private",
        cache_root=tmp / "cache",
        metadata={"dof": 2},
    )
    config.optimizer.max_generations = 5
    config.optimizer.population_size = 8
    config.validation.episodes = 10
    config.validation.success_rate_threshold = 0.0
    config.auto_adjustment.max_iterations = 1
    t0 = time.perf_counter()
    pipeline = CalibrationPipeline(config)
    result = pipeline.run(
        base_urdf_path=_urdf(tmp), topology_hash=KEY.topology_hash, topology_vector=None
    )
    dt = time.perf_counter() - t0
    return {
        "refresh_cost_s": round(dt, 2),
        "certified": bool(result.certified),
        "wrote_to_cache": result.cache_entry_dir is not None,
    }


def _cli_lookup(*args: str) -> tuple[int, dict[str, Any] | None, str]:
    """Run the real ``isonome cache lookup`` and parse its JSON payload.

    Returns ``(exit_code, payload_or_None, output_text)``.  A refusal without
    ``--json`` prints one ``error:`` line on stderr (no JSON), so
    ``payload`` is then ``None`` and ``output_text`` carries the message.
    """
    from typer.testing import CliRunner

    from isonome.cli import app as cli_app

    result = CliRunner().invoke(cli_app, ["cache", "lookup", *args])
    text = result.output
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None
    return result.exit_code, payload, text.strip()


def _pin_channel() -> dict[str, Any]:
    """Measure the read-path pin channel (DEP-070) through the real CLI.

    One entry is written to a temp cache and read four times: fresh under
    ``--max-age 3600`` (must pass), then backdated 24 h and read under
    ``--max-age 3600`` (default: refuse), with ``--allow-stale`` (must pass),
    and with no bound (must pass).  The clock is injected into ``now`` so the
    age is exact.
    """
    tmp = pathlib.Path(tempfile.mkdtemp())
    cache, _ = _cache(tmp)
    root = cache.root
    base = ["--cache-root", str(root), KEY.topology_hash, KEY.task_type, KEY.vla_version]
    now = time.time()

    fresh_rc, fresh, fresh_text = _cli_lookup(*base, "--max-age", "3600")
    fresh_keys = sorted(fresh.keys()) if fresh else []

    meta_path = cache._entry_dir(KEY, "public") / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["created_at"] = now - 86400.0
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    stale_rc, stale_payload, stale_text = _cli_lookup(*base, "--max-age", "3600")
    allow_rc, allow_payload, _allow_text = _cli_lookup(
        *base, "--max-age", "3600", "--allow-stale"
    )
    unbounded_rc, unbounded_payload, _unbounded_text = _cli_lookup(*base)

    age = cache.entry_age(KEY, now=now, max_age=3600)
    return {
        "age_24h_s": 86400.0,
        "payload_keys": fresh_keys,
        "payload_has_age_s": "age_s" in fresh_keys,
        "payload_has_stale": "stale" in fresh_keys,
        "fresh_max_age_rc": fresh_rc,
        "fresh_exact_match": bool(fresh and fresh.get("exact_match") is not None),
        "fresh_stale": None if not fresh else fresh.get("stale"),
        "stale_max_age_rc": stale_rc,
        "stale_refusal_is_error_line": stale_text.startswith("error:"),
        "stale_refusal_names_revision": "revision 1" in stale_text,
        "stale_refusal_names_age": "age 86400s" in stale_text,
        "stale_refusal_names_bound": "--max-age 3600s" in stale_text,
        "stale_refusal_suggests_override": "--allow-stale" in stale_text,
        "allow_stale_rc": allow_rc,
        "allow_stale_exact_match": bool(
            allow_payload and allow_payload.get("exact_match") is not None
        ),
        "allow_stale_stale_flag": None if not allow_payload else allow_payload.get("stale"),
        "unbounded_rc": unbounded_rc,
        "unbounded_stale_flag": None
        if not unbounded_payload
        else unbounded_payload.get("stale"),
        "entry_age_s": None if age is None else round(age.age_s or 0.0, 6),
        "entry_age_reason": None if age is None else age.reason,
        "get_refuses_stale": cache.get(KEY, now=now, max_age=3600) is None,
        "get_passes_fresh": cache.get(KEY, now=now, max_age=86400.0 * 2) is not None,
        "is_stale_24h": cache.is_stale(KEY, now=now, max_age=3600),
        "is_stale_unbounded": cache.is_stale(KEY, now=now),
    }


def owner_cell() -> dict[str, Any]:
    tmp = pathlib.Path(tempfile.mkdtemp())
    cache, _ = _cache(tmp)
    got = cache.get(KEY)
    assert got is not None
    meta = json.loads(
        (cache._entry_dir(KEY, "public") / "meta.json").read_text(encoding="utf-8")
    )

    lookup_options = [o for o in _option_names("cache_lookup") if o.startswith("--")]
    get_params = list(inspect.signature(CalibrationCache.get).parameters)
    put_params = list(inspect.signature(CalibrationCache.put).parameters)
    pin_channel = _pin_channel()
    payload_keys = set(got.to_dict().keys()) | set(pin_channel["payload_keys"])
    cache_importers = _importers("praxis.calibration_cache")
    calibrator_and_cache = sorted(
        set(_importers("praxis.calibration_cache"))
        & set(_importers("cognition.reasoning"))
    )

    field_names = sorted(set(meta.keys()) | set(got.manifest.keys()))
    owner_matches = [
        f for f in field_names if any(t in f.lower() for t in OWNER_TOKENS)
    ]

    return {
        "refresh": {
            "put_call_sites": _put_sites(),
            "put_call_site_count": len(_put_sites()),
            "write_authority": "CalibrationPipeline.run (issuer) and CLI `cache put`",
            "cli_commands": _command_names(),
            "operator_command_present": "calibrate" in _command_names(),
            "loop_modules_with_cache_access": [
                m
                for m in cache_importers
                if m
                not in (
                    "isonome/cli.py",
                    "isonome/praxis/calibration/pipeline.py",
                    "isonome/praxis/__init__.py",
                )
            ],
            **_refresh_cost(),
        },
        "pin": {
            "get_signature": get_params,
            "put_signature": put_params,
            "get_accepts_now_or_max_age": any(
                p in get_params
                for p in ("now", "max_age", "max_evidence", "stale_only")
            ),
            "owner_field_matches": owner_matches,
            "snapshot_fields_that_could_hold_a_pin": owner_matches,
            "lookup_options": lookup_options,
            "lookup_has_max_age": any("age" in o for o in lookup_options),
            "lookup_has_json_flag": any("json" in o for o in lookup_options),
            "lookup_has_allow_stale": any("stale" in o for o in lookup_options),
        },
        "pin_channel": pin_channel,
        "report": {
            "get_call_sites": _get_sites(),
            "lookup_payload_keys": sorted(payload_keys),
            "payload_has_age": any(
                k in payload_keys for k in ("age_s", "age", "measured_at")
            ),
            "payload_has_created_at": "created_at" in payload_keys,
            "meta_has_created_at": "created_at" in meta,
            "payload_has_evidence": "sim_metrics" in payload_keys,
            "cli_refusal_condition": "uncertified, or stale under --max-age "
            "(--allow-stale / --include-uncertified override)",
        },
        "joint": {
            "modules_importing_both_cache_and_calibrator": calibrator_and_cache,
            "modules_importing_both_count": len(calibrator_and_cache),
        },
    }


# ---------------------------------------------------------------------------
# entry points
# ---------------------------------------------------------------------------


def run() -> dict[str, Any]:
    return {
        "A_claim": claim_cell(),
        "B_disagreement": disagreement_cell(),
        "C_monitor": monitor_cell(),
        "D_owner": owner_cell(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    parser.add_argument("--cell", default="", help="one cell letter, e.g. C")
    args = parser.parse_args()

    logging.disable(logging.CRITICAL)
    result = run()
    if args.cell:
        key = next(k for k in result if k.startswith(args.cell.upper()))
        result = {key: result[key]}

    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return

    for cell, data in result.items():
        print(f"\n== {cell}")
        print(json.dumps(data, indent=2, default=str))


if __name__ == "__main__":
    main()
