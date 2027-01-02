"""Certification · age is not the predicate — the dashboard's read of DEP-069..071.

``isonome/praxis/calibration/pipeline.py`` writes a manifest that says only
``{certified: true, success_rate: 0.994, iterations: 2}``.  The evidence behind
that number — ``episodes``, ``successes``, ``threshold`` — is written to
``sim_metrics.validation``, which the only reader of the claim
(``isonome/cli.py``'s uncertified refusal) never opens.  On the read side,
``CalibrationCache.get(key, namespace, revision)`` has no ``now``/``max_age``,
the lookup payload has no ``age_s`` and no ``created_at`` (``meta.json`` does,
but the read path drops it), and no field in meta or manifest can hold an
owner, pin or expiry.  So "is this certification still good?" is undecidable
from the claim, and no role in the framework owns the answer.

Direction 14 answered the ownership question (issuer owns claim + expiry,
verifier owns refusal as a read-path predicate, refresh is issuer-only) and
gated it on a monitor: an anytime-valid e-process on the claim's own outcome
stream, testing the **contract** threshold (``0.99``) and not the reported
point estimate (``0.994``).  DEP-069 (the monitor + join), DEP-070 (the pin
channel) and DEP-071 (the claim's evidence fields) are the three open items.

This module is the dashboard's static twin of ``examples/stale_cert_probe.py``
cells A–D, re-derived rather than imported:

  * **the claim** — a real ``CalibrationPipeline.run`` writes an artifact to a
    temp cache; the panel reads back the manifest it wrote and reports what is
    in it and what is absent (the probe's cell A used a hand-shaped package),
    plus who reads the claim and who reads the evidence (AST/text scan of
    ``isonome/**/*.py``);
  * **the monitor** — the construction direction 14's gate requires (α,
    alternatives, threshold 1/α, horizon) and whether any module under
    ``isonome/`` implements it (identifier scan: 0 hits), then the measured
    null ever-alarm rates (mixture e-process vs a repeated fixed z-test) and
    the delay table at both nulls (the point claim vs the contract);
  * **the owner** — ``put``/``get`` call sites, signatures, the CLI lookup's
    options, loop modules with cache access, modules importing both the cache
    and the calibrator, the payload's keys, and owner-token field matches.

``flags`` are True while the defect is observable (``dep069``: no monitor and
no join; ``dep070``: no age and no pin channel; ``dep071``: the claim carries
no evidence).  The contract statements describe the measurement and hold in
either state — a fix that lands will flip a flag and fail the statement it
addresses, which is the point: the panel is the observation a fix is read
against.  The panel does not run the probe's refresh-cost arm (a calibration
pipeline run already happens for the claim; its wall time is reported as
``write_s``).
"""

from __future__ import annotations

import ast
import dataclasses
import json
import math
import pathlib
import re
import tempfile
import time
from typing import Any

import numpy as np

# ── the construction, read from the direction and the probes ─────────────
#: the certified run's reported claim (DEP-058) — a point estimate, not a test
P0_CLAIM = 0.994
#: the threshold the certification actually used (read from CalibrationConfig)
P0_CONTRACT_FALLBACK = 0.99
ALPHA = 0.05
ALTS = (0.40, 0.55, 0.70, 0.85, 0.93, 0.97)
WINDOW = 200
GAP = 0.05
HORIZON = 2000
NULL_RUNS = 1000
FIXED_RUNS = 600
DELAY_RUNS = 200
DELAY_HORIZON = 3000
DELAY_POINTS = (0.97, 0.95, 0.90, 0.85, 0.70)
KEY_TOPOLOGY = "a" * 64
PIPELINE_EPISODES = 20
PIPELINE_THRESHOLD = 0.0

#: identifiers that would mean a monitor exists in the framework
MONITOR_IDENTIFIERS = (
    "CertificationMonitor",
    "StaleCertificationReport",
    "e_process",
    "eprocess",
    "e_value",
    "evalue",
    "anytime_valid",
    "log_e",
    "ville_bound",
)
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
AGE_KEYS = ("age_s", "age", "max_age", "measured_at")
EVIDENCE_KEYS = ("episodes", "successes", "threshold")
WRITE_AUTHORITY = "CalibrationPipeline.run (issuer) and CLI `cache put`"
OPEN_ITEMS = ["DEP-069", "DEP-070", "DEP-071"]


# ── small helpers ────────────────────────────────────────────────────────
def _py_files(root: pathlib.Path) -> list[pathlib.Path]:
    return sorted((root / "isonome").rglob("*.py"))


def _importers(root: pathlib.Path, module_fragment: str) -> list[str]:
    """Modules under isonome/ whose AST imports ``module_fragment``."""
    out: list[str] = []
    for path in _py_files(root):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        hit = False
        for node in ast.walk(tree):
            from_import = (
                isinstance(node, ast.ImportFrom)
                and bool(node.module)
                and module_fragment in node.module
            )
            plain_import = isinstance(node, ast.Import) and any(
                module_fragment in alias.name for alias in node.names
            )
            if from_import or plain_import:
                hit = True
        if hit:
            out.append(str(path.relative_to(root)))
    return out


def _function_source(root: pathlib.Path, rel: str, func_name: str) -> str | None:
    """The source lines of one function, read from the file."""
    path = root / rel
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == func_name
        ):
            if node.end_lineno is None:
                return None
            lines = text.splitlines()[node.lineno - 1 : node.end_lineno]
            return "\n".join(lines)
    return None


def _option_names(root: pathlib.Path, func_name: str) -> list[str]:
    """Long option names of one CLI command, from cli.py's AST."""
    try:
        tree = ast.parse((root / "isonome" / "cli.py").read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return []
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


def _command_names(root: pathlib.Path) -> list[str]:
    try:
        tree = ast.parse((root / "isonome" / "cli.py").read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return []
    cmds: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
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


def _call_sites(root: pathlib.Path, attr: str, importers: list[str]) -> list[str]:
    """``cache.<attr>(`` / ``_cache.<attr>(`` call sites inside the cache's importers."""
    pat = re.compile(rf"(?:\._?cache|cache)\.{attr}\(")
    sites: list[str] = []
    for rel in importers:
        if rel.endswith("calibration_cache.py"):
            continue
        path = root / rel
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for i, line in enumerate(lines, 1):
            if pat.search(line):
                sites.append(f"{rel}:{i}")
    return sites


def _lookup_envelope_keys(root: pathlib.Path) -> list[str]:
    """Keys of the `cache lookup` result dict, read from cli.py's AST."""
    try:
        tree = ast.parse((root / "isonome" / "cli.py").read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.FunctionDef) and node.name == "cache_lookup"):
            continue
        keys: list[str] = []
        for sub in ast.walk(node):
            if isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
                if sub.target.id == "result" and isinstance(sub.value, ast.Dict):
                    for k in sub.value.keys:
                        if (
                            isinstance(k, ast.Constant)
                            and isinstance(k.value, str)
                            and k.value not in keys
                        ):
                            keys.append(k.value)
                continue
            if not isinstance(sub, ast.Assign):
                continue
            for target in sub.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "result"
                    and isinstance(sub.value, ast.Dict)
                ):
                    for k in sub.value.keys:
                        if (
                            isinstance(k, ast.Constant)
                            and isinstance(k.value, str)
                            and k.value not in keys
                        ):
                            keys.append(k.value)
                elif (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "result"
                    and isinstance(target.slice, ast.Constant)
                    and isinstance(target.slice.value, str)
                    and target.slice.value not in keys
                ):
                    keys.append(target.slice.value)
        return keys
    return []


def _monitor_hits(root: pathlib.Path) -> list[str]:
    """Identifiers under isonome/ that would mean an anytime-valid monitor exists."""
    hits: list[str] = []
    for path in _py_files(root):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
            elif isinstance(
                node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
            ):
                names.add(node.name)
        found = sorted(names & set(MONITOR_IDENTIFIERS))
        if found:
            hits.append(f"{path.relative_to(root)}:{','.join(found)}")
    return hits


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


# ── the claim: what the pipeline actually writes ─────────────────────────
def _claim(root: pathlib.Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one real calibration and read back the claim it wrote.

    Returns ``(claim, owner_facts)`` — the second is the payload/meta read the
    owner block reuses so the panel runs the pipeline once.
    """
    from isonome.praxis.calibration.config import CalibrationConfig
    from isonome.praxis.calibration.pipeline import CalibrationPipeline
    from isonome.praxis.calibration_cache import CalibrationCache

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
    config.validation.episodes = PIPELINE_EPISODES
    config.validation.success_rate_threshold = PIPELINE_THRESHOLD
    config.auto_adjustment.max_iterations = 1
    t0 = time.perf_counter()
    result = CalibrationPipeline(config).run(
        base_urdf_path=_urdf(tmp), topology_hash=KEY_TOPOLOGY, topology_vector=None
    )
    write_s = time.perf_counter() - t0

    cache = CalibrationCache(root_dir=tmp / "cache")
    pkg = cache.get(result.cache_key, namespace="private")
    if pkg is None:
        raise RuntimeError(
            "the pipeline wrote a cache entry the cache could not read back"
        )
    entry_dir = pathlib.Path(result.cache_entry_dir)
    meta = json.loads((entry_dir / "meta.json").read_text(encoding="utf-8"))
    history = cache.history(result.cache_key)

    manifest = pkg.manifest
    claim_keys = sorted(manifest.keys())
    validation = pkg.sim_metrics.get("validation", {})
    evidence_keys = sorted(validation.keys())
    fields = sorted(set(meta.keys()) | set(claim_keys))
    owner_matches = [f for f in fields if any(t in f.lower() for t in OWNER_TOKENS)]

    # who reads the claim / the evidence: modules whose source reads them
    claim_readers: list[str] = []
    claim_re = re.compile(r"""manifest(?:\.get\(|\[)\s*["']success_rate["']""")
    evidence_readers: list[str] = []
    for path in _py_files(root):
        rel = str(path.relative_to(root))
        if path.name == "calibration_cache.py":
            continue
        text = path.read_text(encoding="utf-8")
        if claim_re.search(text):
            claim_readers.append(rel)
        if path.name in ("pipeline.py", "exporter.py"):
            continue
        if "sim_metrics" in text:
            evidence_readers.append(rel)

    claim = {
        "manifest_keys": claim_keys,
        "claim_fields": {
            "certified": manifest.get("certified"),
            "success_rate": manifest.get("success_rate"),
            "iterations": manifest.get("iterations"),
        },
        "claim_carries_episodes": any(k in manifest for k in EVIDENCE_KEYS),
        "claim_carries_measured_at": any(
            k in manifest for k in ("measured_at", "created_at", "timestamp")
        ),
        "evidence_location": "sim_metrics.validation",
        "evidence_keys": evidence_keys,
        "evidence_episodes": validation.get("episodes"),
        "evidence_successes": validation.get("successes"),
        "evidence_threshold": validation.get("threshold"),
        "evidence_readers": evidence_readers,
        "meta_keys": sorted(meta.keys()),
        "meta_created_at_present": "created_at" in meta,
        "snapshot_has_age_field": any(k in fields for k in AGE_KEYS),
        "snapshot_has_revision": int(meta.get("revision", 0)),
        "history_lines": len(history),
        "owner_field_matches": owner_matches,
        "claim_readers": claim_readers,
        "claim_reader_count": len(claim_readers),
        "cache_importers": _importers(root, "praxis.calibration_cache"),
        "calibrator_importers": _importers(root, "cognition.reasoning"),
        "config_episodes": PIPELINE_EPISODES,
        "config_threshold": PIPELINE_THRESHOLD,
        "write_s": round(write_s, 2),
    }
    owner_facts = {
        "meta": meta,
        "payload_keys": sorted(set(pkg.to_dict().keys())),
        "manifest_keys": claim_keys,
        "cache_importers": claim["cache_importers"],
        "calibrator_importers": claim["calibrator_importers"],
        "owner_matches": owner_matches,
    }
    return claim, owner_facts


# ── the monitor: construction + measurement ──────────────────────────────
def _log_e(s: np.ndarray, n: np.ndarray, p0: float) -> np.ndarray:
    """Log mixture e-value for H0: p = p0 against alternatives ``ALTS``.

    Each fixed-alternative likelihood ratio is a nonnegative martingale at
    p = p0 and a supermartingale for every p > p0, so the mixture is too and
    Ville's inequality gives P(ever alarm | H0) <= alpha at threshold 1/alpha.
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
        s = np.cumsum(xs, axis=1)  # column i is the count after n = i + 1 outcomes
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


def _delay_table(p0: float, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    thresh = math.log(1.0 / ALPHA)
    n = np.arange(1, DELAY_HORIZON + 1, dtype=float)
    out: dict[str, Any] = {}
    for p_true in DELAY_POINTS:
        xs = (rng.random((DELAY_RUNS, DELAY_HORIZON)) < p_true).astype(float)
        s = np.cumsum(xs, axis=1)
        log_e = _log_e(s, n, p0)
        hit = log_e >= thresh
        ever = hit.any(axis=1)
        first = np.where(ever, hit.argmax(axis=1) + 1, 0)
        e_delays = first[ever]
        c = np.concatenate([np.zeros((DELAY_RUNS, 1)), s], axis=1)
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


def _stream_evidence(p0: float, successes: int, n: int) -> dict[str, Any]:
    s = np.array([float(successes)])
    nn = np.array([float(n)])
    log_e = float(np.asarray(_log_e(s, nn, p0)).reshape(-1)[0])
    return {
        "log10_e": round(log_e / math.log(10.0), 3),
        "alarmed": bool(log_e >= math.log(1.0 / ALPHA)),
    }


def _contract_threshold() -> float:
    """The threshold the certification used, read from the config dataclass."""
    try:
        from isonome.praxis.calibration.config import (
            CalibrationConfig,
            ValidationConfig,
        )
    except ImportError:
        return P0_CONTRACT_FALLBACK
    for field in dataclasses.fields(CalibrationConfig):
        if field.name != "validation":
            continue
        vtype = ValidationConfig if isinstance(field.type, str) else field.type
        for sub in dataclasses.fields(vtype):
            if (
                sub.name == "success_rate_threshold"
                and sub.default is not dataclasses.MISSING
            ):
                return float(sub.default)
    return P0_CONTRACT_FALLBACK


def _monitor(root: pathlib.Path) -> tuple[dict[str, Any], dict[str, Any]]:
    p0_contract = _contract_threshold()
    hits = _monitor_hits(root)
    static = {
        "alpha": ALPHA,
        "threshold_e": 1.0 / ALPHA,
        "p0_claim": P0_CLAIM,
        "p0_contract": p0_contract,
        "alternative_grid": list(ALTS),
        "horizon": HORIZON,
        "null_runs": NULL_RUNS,
        "delay_runs": DELAY_RUNS,
        "window": WINDOW,
        "gap": GAP,
        "implemented": bool(hits),
        "definitions_in_source": hits,
    }
    measured = {
        "null_claim": _null_false_alarm(NULL_RUNS, HORIZON, P0_CLAIM, seed=11),
        "null_contract": _null_false_alarm(NULL_RUNS, HORIZON, p0_contract, seed=12),
        "repeated_fixed_test": _fixed_test_false_alarm(
            FIXED_RUNS, HORIZON, P0_CLAIM, seed=13
        ),
        "delay_claim_p0": _delay_table(P0_CLAIM, seed=21),
        "delay_contract_p0": _delay_table(p0_contract, seed=22),
        "drift_0.70_at_400_claim": _stream_evidence(P0_CLAIM, 280, 400),
        "drift_0.70_at_400_contract": _stream_evidence(p0_contract, 280, 400),
    }
    return static, measured


def _disagreement() -> dict[str, Any]:
    """Feed the calibrator 400 outcomes at 0.70 while the claim still says 0.994."""
    from isonome.cognition.reasoning import ConfidenceCalibrator

    cal = ConfidenceCalibrator(num_bins=10, window_size=WINDOW)
    for i in range(400):
        cal.record(0.9, (i % 10) < 7)
    snaps = list(cal._predictions)[-WINDOW:]
    window_accuracy = sum(1 for _, ok in snaps if ok) / len(snaps)
    state = cal.calibration_state(window=True)
    return {
        "outcomes": 400,
        "predicted_confidence": 0.9,
        "measured_accuracy": 0.70,
        "window_accuracy": round(window_accuracy, 6),
        "window_ece": round(state["ece"], 6),
        "n_eff": state["n_eff"],
        "gap_vs_reference_claim": round(P0_CLAIM - window_accuracy, 6),
    }


# ── the owner: who can act ───────────────────────────────────────────────
def _cli_lookup(*args: str) -> tuple[int, dict[str, Any] | None, str]:
    """Run the real ``isonome cache lookup``; return (rc, json_or_None, text)."""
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

    Mirrors ``examples/stale_cert_probe.py::_pin_channel``: a certified entry
    in a temp cache is read fresh under ``--max-age``, then backdated 24 h and
    read again (default refusal, ``--allow-stale``, no bound).
    """
    from isonome.praxis.calibration_cache import (
        CacheKey,
        CalibrationCache,
        CertifiedPolicyPackage,
    )

    tmp = pathlib.Path(tempfile.mkdtemp())
    cache = CalibrationCache(root_dir=tmp / "cache")
    key = CacheKey(topology_hash=KEY_TOPOLOGY, task_type="reach", vla_version="openvla-test")
    cache.put(
        key,
        CertifiedPolicyPackage(manifest={"certified": True, "success_rate": P0_CLAIM}),
    )
    base = ["--cache-root", str(cache.root), KEY_TOPOLOGY, "reach", "openvla-test"]
    now = time.time()

    fresh_rc, fresh, _fresh_text = _cli_lookup(*base, "--max-age", "3600")
    fresh_keys = sorted(fresh.keys()) if fresh else []

    meta_path = cache._entry_dir(key, "public") / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["created_at"] = now - 86400.0
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    stale_rc, _stale_payload, stale_text = _cli_lookup(*base, "--max-age", "3600")
    allow_rc, allow_payload, _allow_text = _cli_lookup(
        *base, "--max-age", "3600", "--allow-stale"
    )
    unbounded_rc, unbounded_payload, _unbounded_text = _cli_lookup(*base)

    age = cache.entry_age(key, now=now, max_age=3600)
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
        "get_refuses_stale": cache.get(key, now=now, max_age=3600) is None,
        "get_passes_fresh": cache.get(key, now=now, max_age=86400.0 * 2) is not None,
        "is_stale_24h": cache.is_stale(key, now=now, max_age=3600),
        "is_stale_unbounded": cache.is_stale(key, now=now),
    }


def _owner(root: pathlib.Path, facts: dict[str, Any]) -> dict[str, Any]:
    import inspect

    from isonome.praxis.calibration_cache import CalibrationCache

    get_params = list(inspect.signature(CalibrationCache.get).parameters)
    put_params = list(inspect.signature(CalibrationCache.put).parameters)
    lookup_options = [
        o for o in _option_names(root, "cache_lookup") if o.startswith("--")
    ]
    lookup_src = _function_source(root, "isonome/cli.py", "cache_lookup") or ""
    envelope = _lookup_envelope_keys(root)
    payload_keys = sorted(set(facts["payload_keys"]) | set(envelope))
    meta = facts["meta"]
    cache_importers = facts["cache_importers"]
    calibrator_importers = facts["calibrator_importers"]
    both = sorted(set(cache_importers) & set(calibrator_importers))
    commands = _command_names(root)
    loop_modules = [
        m
        for m in cache_importers
        if m
        not in (
            "isonome/cli.py",
            "isonome/praxis/calibration/pipeline.py",
            "isonome/praxis/__init__.py",
        )
    ]
    put_sites = _call_sites(root, "put", cache_importers)
    get_sites = _call_sites(root, "get", cache_importers)
    return {
        "refresh": {
            "put_call_sites": put_sites,
            "put_call_site_count": len(put_sites),
            "write_authority": WRITE_AUTHORITY,
            "cli_commands": commands,
            "operator_command_present": "calibrate" in commands,
            "loop_modules_with_cache_access": loop_modules,
        },
        "pin": {
            "get_signature": get_params,
            "put_signature": put_params,
            "get_accepts_now_or_max_age": any(
                p in get_params
                for p in ("now", "max_age", "max_evidence", "stale_only")
            ),
            "owner_field_matches": facts["owner_matches"],
            "snapshot_fields_that_could_hold_a_pin": facts["owner_matches"],
            "lookup_options": lookup_options,
            "lookup_has_max_age": any("age" in o for o in lookup_options),
            "lookup_has_json_flag": any("json" in o for o in lookup_options),
            "lookup_has_allow_stale": any("stale" in o for o in lookup_options),
            "lookup_refusal_mentions_age": any(
                t in lookup_src for t in ("max_age", "age_s", "stale", "now=")
            ),
        },
        "pin_channel": _pin_channel(),
        "report": {
            "get_call_sites": get_sites,
            "lookup_payload_keys": payload_keys,
            "lookup_envelope_keys": envelope,
            "payload_has_age": any(k in payload_keys for k in AGE_KEYS),
            "payload_has_created_at": "created_at" in payload_keys,
            "meta_has_created_at": "created_at" in meta,
            "payload_has_evidence": "sim_metrics" in payload_keys,
            "cli_refusal_condition": (
                "uncertified, or stale under --max-age "
                "(--allow-stale / --include-uncertified override)"
                if any(t in lookup_src for t in ("max_age", "age_s", "stale", "now="))
                else "uncertified only (is_certified_package false)"
            ),
        },
        "joint": {
            "modules_importing_both_cache_and_calibrator": both,
            "modules_importing_both_count": len(both),
        },
    }


# ── contract ─────────────────────────────────────────────────────────────
def _contract(
    claim: dict[str, Any],
    monitor: dict[str, Any],
    owner: dict[str, Any],
    measured: dict[str, Any],
) -> dict[str, bool]:
    pin = owner["pin"]
    report = owner["report"]
    joint = owner["joint"]
    refresh = owner["refresh"]
    delays_c = measured["delay_claim_p0"]
    delays_k = measured["delay_contract_p0"]
    order_ok = True
    for p in delays_c:
        ce, ke = delays_c[p]["e_median"], delays_k[p]["e_median"]
        cw = delays_c[p]["window_median"]
        if ce is None or ke is None or ce > ke:
            order_ok = False
        if cw is not None and ce > cw:
            order_ok = False
    return {
        "claim_is_a_point_estimate_without_n": (
            "success_rate" in claim["manifest_keys"]
            and not claim["claim_carries_episodes"]
            and not claim["claim_carries_measured_at"]
        ),
        "evidence_lives_in_sim_metrics_validation": (
            all(k in claim["evidence_keys"] for k in EVIDENCE_KEYS + ("certified",))
            and claim["evidence_readers"]
            == ["isonome/core/unified_calibration_cache.py"]
        ),
        "entry_points_are_two_put_one_get": (
            refresh["put_call_site_count"] == 2 and len(report["get_call_sites"]) == 1
        ),
        "loop_never_touches_the_cache": refresh["loop_modules_with_cache_access"] == [],
        "monitor_is_anytime_valid_not_repeated": (
            measured["null_claim"]["ever_alarm_rate"] <= ALPHA
            and measured["null_contract"]["ever_alarm_rate"] <= ALPHA
            and measured["repeated_fixed_test"]["ever_alarm_rate"] > ALPHA
        ),
        "delay_orders_point_before_contract_and_e_before_window": bool(order_ok),
        "stale_is_a_read_path_predicate": (
            pin["owner_field_matches"] == []
            and report["meta_has_created_at"]
            and not report["payload_has_created_at"]
            and pin["get_accepts_now_or_max_age"]
            and report["payload_has_age"]
            and pin["lookup_has_max_age"]
            and pin["lookup_has_allow_stale"]
            and pin["lookup_refusal_mentions_age"]
            and joint["modules_importing_both_count"] == 0
        ),
    }


def analyze(root: str | pathlib.Path) -> dict[str, Any]:
    """Static + measured twin of ``examples/stale_cert_probe.py`` cells A–D."""
    root_path = pathlib.Path(root)
    required = (
        root_path / "isonome" / "praxis" / "calibration" / "pipeline.py",
        root_path / "isonome" / "praxis" / "calibration_cache.py",
        root_path / "isonome" / "cli.py",
    )
    if not all(p.exists() for p in required):
        return {
            "available": False,
            "error": "isonome/praxis/calibration/pipeline.py, calibration_cache.py and cli.py must exist at this root.",
            "static": {},
            "measured": {},
            "flags": {},
            "contract": {},
            "contract_held": 0,
            "contract_total": 0,
            "open_items": list(OPEN_ITEMS),
        }
    try:
        claim, facts = _claim(root_path)
        monitor, measured = _monitor(root_path)
        measured["disagreement"] = _disagreement()
        owner = _owner(root_path, facts)
    except Exception as exc:  # noqa: BLE001
        return {
            "available": False,
            "error": f"{type(exc).__name__}: {exc}",
            "static": {},
            "measured": {},
            "flags": {},
            "contract": {},
            "contract_held": 0,
            "contract_total": 0,
            "open_items": list(OPEN_ITEMS),
        }

    contract = _contract(claim, monitor, owner, measured)
    held = sum(1 for v in contract.values() if v)
    flags = {
        "dep069": (not monitor["implemented"])
        and owner["joint"]["modules_importing_both_count"] == 0,
        "dep070": (
            not owner["pin"]["get_accepts_now_or_max_age"]
            or not owner["report"]["payload_has_age"]
            or not owner["pin"]["lookup_has_max_age"]
            or not owner["pin"]["lookup_has_allow_stale"]
            or not owner["pin"]["lookup_refusal_mentions_age"]
            or owner["pin"]["owner_field_matches"] != []
        ),
        "dep071": not claim["claim_carries_episodes"],
        "monitor_implemented": monitor["implemented"],
        "claim_carries_evidence": claim["claim_carries_episodes"],
        "age_on_read": owner["pin"]["get_accepts_now_or_max_age"],
        "pin_channel_reads_age": bool(
            owner["pin_channel"]["fresh_exact_match"]
            and owner["pin_channel"]["stale_max_age_rc"] == 4
            and owner["pin_channel"]["allow_stale_rc"] == 0
        ),
    }
    open_items = [
        dep
        for dep, is_open in (
            ("DEP-069", flags["dep069"]),
            ("DEP-070", flags["dep070"]),
            ("DEP-071", flags["dep071"]),
        )
        if is_open
    ]
    return {
        "available": True,
        "static": {"claim": claim, "monitor": monitor, "owner": owner},
        "measured": measured,
        "flags": flags,
        "contract": contract,
        "contract_held": held,
        "contract_total": len(contract),
        "open_items": open_items,
    }


if __name__ == "__main__":  # pragma: no cover
    import sys

    print(
        json.dumps(
            analyze(sys.argv[1] if len(sys.argv) > 1 else "."), indent=2, default=str
        )
    )
