"""Calibration · retention window — the dashboard's read of DEP-060 / DEP-061.

The panel is the *static twin* of ``examples/calibrator_retention_probe.py``
cells ``A_window``, ``D`` and ``G``: the same claims measured a second way.
Two stores, two consumers:

  - ``_bins`` is the lifetime histogram (never decayed).  It feeds the
    reliability map and the audit summary.
  - ``_predictions`` is the last ``window_size`` outcomes.  It is the
    **authority channel**: ``compute_ece(window=True)``,
    ``compute_bias(window=True)`` and ``calibration_state(window=True)``
    score it, ``n_eff`` is its size, and ``DelegationGate`` guards and
    decides on that one clock (DEP-060, resolved iteration-066).

Empty window ≠ well calibrated: a calibrator with 500 lifetime predictions
and an empty window is ``UNCALIBRATED`` (the guard reads ``n_eff``), not
``WELL_CALIBRATED``.

The contract (iteration-066):

    the window is its own estimate (not the lifetime average); it has its own
    size (``n_eff`` caps at ``window_size`` and is not ``total_predictions``);
    the gate's mode flip is bounded by the window (23 outcomes at every
    lifetime, not N/8 = 126 at N=1000); an empty window is UNCALIBRATED; a
    stream shorter than one window is bit-equal to the lifetime path; and
    ``calibration_state`` reads the same store as the two metrics.

``flags["dep060"]`` fires when any contract statement stops holding.
``flags["dep061"]`` is a separate, *open* item: the midpoint convention gives
a perfectly calibrated conf-0.9 predictor ECE 0.05 = the WELL_CALIBRATED
boundary, so one failure leaves the band.  The panel reports it, it does not
fail the contract on it.
"""

from __future__ import annotations

import ast
import pathlib
from typing import Any

REASONING_SOURCE = "isonome/cognition/reasoning.py"
NUM_BINS = 10
WINDOW_SIZE = 200
CONF = 0.9


# ── static: AST reads of the calibrator surface ────────────────────────


def _class_node(tree: ast.Module, name: str) -> ast.ClassDef | None:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    return None


def _method(cls: ast.ClassDef | None, name: str) -> ast.FunctionDef | None:
    if cls is None:
        return None
    for stmt in cls.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == name:
            return stmt
    return None


def _params(fn: ast.FunctionDef | None) -> list[str]:
    if fn is None:
        return []
    args = fn.args
    return [a.arg for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)]


def _static(root: pathlib.Path) -> tuple[dict[str, Any], bool]:
    path = root / REASONING_SOURCE
    if not path.is_file():
        return {"available": False}, False
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError) as exc:  # noqa: BLE001
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}, False
    cls = _class_node(tree, "ConfidenceCalibrator")
    if cls is None:
        return {"available": False, "error": "ConfidenceCalibrator not found"}, False
    compute_ece = _method(cls, "compute_ece")
    compute_bias = _method(cls, "compute_bias")
    state = _method(cls, "calibration_state")
    properties = {
        stmt.name
        for stmt in cls.body
        if isinstance(stmt, ast.FunctionDef)
        and any(
            isinstance(d, ast.Name) and d.id == "property" for d in stmt.decorator_list
        )
    }
    facts = {
        "available": True,
        "source": REASONING_SOURCE,
        "compute_ece_params": _params(compute_ece),
        "compute_bias_params": _params(compute_bias),
        "compute_ece_has_window": "window" in _params(compute_ece),
        "compute_bias_has_window": "window" in _params(compute_bias),
        "calibration_state_params": _params(state),
        "calibration_state_has_window": "window" in _params(state),
        "properties": sorted(properties),
        "n_eff_is_property": "n_eff" in properties,
        "window_size_is_property": "window_size" in properties,
        "drift_threshold_is_property": "drift_threshold" in properties,
        "summary_defined": _method(cls, "summary") is not None,
    }
    return facts, True


# ── measurement: the behavioural twin of probe cells A_window / D / G ──


def _feed(cal: Any, n: int, accuracy: float) -> None:
    for i in range(n):
        cal.record(CONF, (i % 10) < round(accuracy * 10))


def _warm(n: int) -> Any:
    from isonome.cognition.reasoning import ConfidenceCalibrator

    cal = ConfidenceCalibrator(num_bins=NUM_BINS, window_size=WINDOW_SIZE)
    _feed(cal, n, accuracy=0.9)
    return cal


class LifetimeCalibrator:
    """The pre-fix estimator as a twin (probe cell D's control arm).

    Built by wrapping the production class: it ignores the ``window=``
    argument (so the gate's windowed read falls back to the lifetime
    histogram) and reports ``n_eff == total_predictions``.
    """

    def __init__(self, num_bins: int = NUM_BINS, window_size: int = WINDOW_SIZE) -> None:
        from isonome.cognition.reasoning import ConfidenceCalibrator

        self._inner = ConfidenceCalibrator(num_bins=num_bins, window_size=window_size)

    def record(self, confidence: float, actual_success: bool) -> None:
        self._inner.record(confidence, actual_success)

    def compute_ece(self, window: Any = None) -> float:
        return self._inner.compute_ece()

    def compute_bias(self, window: Any = None) -> float:
        return self._inner.compute_bias()

    @property
    def n_eff(self) -> int:
        return self._inner.total_predictions

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _action(risk: int = 2) -> Any:
    from isonome.praxis.orchestrator import Action, ActionRisk

    return Action(description="dashboard action", tool_name="dashboard", risk=ActionRisk(risk))


def _gate_flip(cal: Any, lifetime: int, max_outcomes: int = 4000) -> dict[str, Any]:
    from isonome.praxis.delegation import (
        DelegationDecision,
        DelegationGate,
        DelegationMode,
    )

    gate = DelegationGate(calibrator=cal)
    action = _action(2)
    before_mode = gate.compute_calibration_mode().name
    ece_flip = mode_flip = decision_flip = None
    for k in range(1, max_outcomes + 1):
        cal.record(CONF, False)
        if ece_flip is None and cal.compute_ece(window=True) > gate.ece_threshold:
            ece_flip = k
        if mode_flip is None and gate.compute_calibration_mode() is not DelegationMode.MODERATE:
            mode_flip = k
        if decision_flip is None and gate.check(action) is DelegationDecision.DELEGATE:
            decision_flip = k
        if all(v is not None for v in (ece_flip, mode_flip, decision_flip)):
            break
    return {
        "lifetime": lifetime,
        "before_mode": before_mode,
        "outcomes_to_ece_over_threshold": ece_flip,
        "outcomes_to_mode_flip": mode_flip,
        "outcomes_to_decision_flip": decision_flip,
        "after_mode": gate.compute_calibration_mode().name,
    }


def _measure() -> dict[str, Any]:
    from isonome.cognition.reasoning import ConfidenceCalibrator
    from isonome.praxis.delegation import DelegationGate

    # (1) window vs lifetime on a stream with a poisoned lifetime
    cal = ConfidenceCalibrator(num_bins=NUM_BINS, window_size=WINDOW_SIZE)
    _feed(cal, 5, accuracy=0.0)
    _feed(cal, 250, accuracy=1.0)
    state_window = cal.calibration_state(window=True)
    state_lifetime = cal.calibration_state()
    stream = {
        "n_eff": cal.n_eff,
        "total_predictions": cal.total_predictions,
        "window_size": cal.window_size,
        "lifetime_ece": round(cal.compute_ece(), 6),
        "window_ece": round(cal.compute_ece(window=True), 6),
        "lifetime_bias": round(cal.compute_bias(), 6),
        "window_bias": round(cal.compute_bias(window=True), 6),
        "window_ece_repr": repr(cal.compute_ece(window=True)),
        "window_differs_from_lifetime": cal.compute_ece(window=True) != cal.compute_ece(),
        "window_bias_differs_from_lifetime": cal.compute_bias(window=True)
        != cal.compute_bias(),
        "window_overconfident": bool(state_window["overconfident"]),
        "window_underconfident": bool(state_window["underconfident"]),
        "lifetime_overconfident": bool(state_lifetime["overconfident"]),
        "state_window_n_eff": state_window["n_eff"],
        "state_window_ece": round(state_window["ece"], 6),
        "state_window_bias": round(state_window["bias"], 6),
        "state_matches_metrics": (
            state_window["ece"] == cal.compute_ece(window=True)
            and state_window["bias"] == cal.compute_bias(window=True)
            and state_window["n_eff"] == cal.n_eff
        ),
        "window_k10_ece": round(cal.compute_ece(window=10), 6),
    }

    # (2) a stream shorter than one window is bit-equal to the lifetime path
    short = ConfidenceCalibrator(num_bins=NUM_BINS, window_size=WINDOW_SIZE)
    _feed(short, 10, accuracy=0.9)
    short_row = {
        "n": short.total_predictions,
        "n_eff": short.n_eff,
        "ece": round(short.compute_ece(), 6),
        "window_ece": round(short.compute_ece(window=True), 6),
        "ece_equal": short.compute_ece(window=True) == short.compute_ece(),
        "bias_equal": short.compute_bias(window=True) == short.compute_bias(),
        "n_eff_equals_total": short.n_eff == short.total_predictions,
    }

    # (3) n_eff caps at window_size, not total_predictions
    capped = ConfidenceCalibrator(num_bins=NUM_BINS, window_size=50)
    _feed(capped, 200, accuracy=0.9)
    cap_row = {
        "window_size": capped.window_size,
        "n_eff": capped.n_eff,
        "total_predictions": capped.total_predictions,
        "n_eff_caps_at_window": capped.n_eff == capped.window_size,
        "n_eff_is_not_total": capped.n_eff != capped.total_predictions,
    }

    # (4) the gate's mode flip: production (window) vs legacy (lifetime) twin
    lifetime = 1000
    prod = _warm(lifetime)
    legacy = LifetimeCalibrator(num_bins=NUM_BINS, window_size=WINDOW_SIZE)
    _feed(legacy, lifetime, accuracy=0.9)
    prod_row = _gate_flip(prod, lifetime)
    legacy_row = _gate_flip(legacy, lifetime)
    by_lifetime = {
        f"N{n}": _gate_flip(_warm(n), n)["outcomes_to_decision_flip"]
        for n in (200, 1000, 5000)
    }
    gate_row = {
        "lifetime": lifetime,
        "production": prod_row,
        "legacy": legacy_row,
        "outcomes_to_decision_flip": prod_row["outcomes_to_decision_flip"],
        "legacy_outcomes_to_decision_flip": legacy_row["outcomes_to_decision_flip"],
        "decision_flip_ratio": (
            round(
                legacy_row["outcomes_to_decision_flip"]
                / prod_row["outcomes_to_decision_flip"],
                1,
            )
            if prod_row["outcomes_to_decision_flip"] and legacy_row["outcomes_to_decision_flip"]
            else None
        ),
        "by_lifetime": by_lifetime,
        "flat_across_lifetime": len(set(by_lifetime.values())) == 1,
        "ece_threshold": DelegationGate(calibrator=prod).ece_threshold,
        "min_predictions": DelegationGate(calibrator=prod).min_predictions,
    }

    # (5) guard: 500 lifetime predictions and an empty window
    empty = ConfidenceCalibrator(num_bins=NUM_BINS, window_size=WINDOW_SIZE)
    _feed(empty, 500, accuracy=0.9)
    empty._predictions.clear()
    empty_gate = DelegationGate(calibrator=empty)
    legacy_empty = LifetimeCalibrator(num_bins=NUM_BINS, window_size=WINDOW_SIZE)
    _feed(legacy_empty, 500, accuracy=0.9)
    legacy_empty._inner._predictions.clear()
    legacy_empty_gate = DelegationGate(calibrator=legacy_empty)
    guard = {
        "total_predictions": empty.total_predictions,
        "window_len": empty.n_eff,
        "production_mode": empty_gate.compute_calibration_mode().name,
        "production_passes_guard": empty.n_eff >= empty_gate.min_predictions,
        "legacy_mode": legacy_empty_gate.compute_calibration_mode().name,
        "legacy_passes_guard": legacy_empty.total_predictions
        >= legacy_empty_gate.min_predictions,
    }

    # (6) DEP-061 (open): the midpoint convention is a floor of half a bin
    perfect = ConfidenceCalibrator(num_bins=NUM_BINS, window_size=WINDOW_SIZE)
    _feed(perfect, 1000, accuracy=0.9)
    perfect_gate = DelegationGate(calibrator=perfect)
    floor = {
        "ece": round(perfect.compute_ece(), 6),
        "mce": round(perfect.compute_mce(), 6),
        "bias": round(perfect.compute_bias(), 6),
        "mode": perfect_gate.compute_calibration_mode().name,
        "is_overconfident": bool(perfect.is_overconfident),
    }
    one_more = None
    for k in range(1, 10):
        perfect.record(CONF, False)
        if one_more is None and perfect_gate.compute_calibration_mode().name != "WELL_CALIBRATED":
            one_more = k
    sweep: dict[str, float] = {}
    for c in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        s = ConfidenceCalibrator(num_bins=NUM_BINS)
        hits = round(c * 100)
        for i in range(200):
            s.record(c, (i % 100) < hits)
        sweep[f"{c:.2f}"] = round(s.compute_ece(), 4)
    midpoint = ConfidenceCalibrator(num_bins=NUM_BINS)
    for i in range(400):
        midpoint.record(CONF, (i % 20) < 19)  # 95% accurate in bin 9 (midpoint 0.95)
    estimator = {
        "perfect_at_0.9": floor,
        "perfect_ece_repr": repr(perfect.compute_ece()),
        "outcomes_to_leave_WELL_CALIBRATED": one_more,
        "ece_sweep_perfectly_calibrated": sweep,
        "max_ece_of_a_perfect_predictor": round(max(sweep.values()), 4),
        "accuracy_at_bin_midpoint": {
            "ece": round(midpoint.compute_ece(), 6),
            "bias": round(midpoint.compute_bias(), 6),
        },
        "well_calibrated_boundary": 0.05,
        "floor_equals_half_bin_width": round(0.05 == 0.5 / NUM_BINS, 1),
    }

    return {
        "stream": stream,
        "short_window": short_row,
        "cap": cap_row,
        "gate": gate_row,
        "guard": guard,
        "estimator": estimator,
    }


# ── contract checks ────────────────────────────────────────────────────


def _contract(static: dict[str, Any], measured: dict[str, Any]) -> dict[str, bool]:
    stream = measured.get("stream", {})
    short = measured.get("short_window", {})
    cap = measured.get("cap", {})
    gate = measured.get("gate", {})
    guard = measured.get("guard", {})
    est = measured.get("estimator", {})
    by_lifetime = gate.get("by_lifetime", {})
    return {
        # the window is its own estimate, not the lifetime average
        "window_is_its_own_estimate": bool(
            stream.get("window_differs_from_lifetime")
            and stream.get("window_bias_differs_from_lifetime")
            and static.get("compute_ece_has_window")
            and static.get("compute_bias_has_window")
        ),
        # ...and it has its own sample size
        "window_has_its_own_size": bool(
            cap.get("n_eff_caps_at_window")
            and cap.get("n_eff_is_not_total")
            and stream.get("state_window_n_eff") == stream.get("n_eff")
            and static.get("n_eff_is_property")
        ),
        # the gate's mode flip is bounded by the window, not by lifetime / 8
        "gate_flips_on_the_window": bool(
            gate.get("outcomes_to_decision_flip") == 23
            and gate.get("legacy_outcomes_to_decision_flip") == 126
            and gate.get("flat_across_lifetime")
            and set(by_lifetime.values()) == {23}
            and gate.get("decision_flip_ratio") == 5.5
        ),
        # an empty window is UNCALIBRATED, not WELL_CALIBRATED
        "empty_window_is_uncalibrated": bool(
            guard.get("production_mode") == "UNCALIBRATED"
            and not guard.get("production_passes_guard")
            and guard.get("legacy_mode") == "WELL_CALIBRATED"
            and guard.get("legacy_passes_guard")
        ),
        # below one window the windowed path is bit-equal to the lifetime one
        "short_history_is_bit_equal": bool(
            short.get("ece_equal")
            and short.get("bias_equal")
            and short.get("n_eff_equals_total")
        ),
        # one store, three readers: state == ece == bias == n_eff
        "state_reads_the_same_store": bool(
            stream.get("state_matches_metrics")
            and stream.get("state_window_ece") == stream.get("window_ece")
            and stream.get("state_window_bias") == stream.get("window_bias")
            and static.get("calibration_state_has_window")
        ),
        # DEP-061 is still open: the midpoint floor equals the WELL boundary
        "estimator_floor_reportable": bool(
            est.get("max_ece_of_a_perfect_predictor") == 0.05
            and est.get("floor_equals_half_bin_width") == 1
        ),
    }


def analyze(root: pathlib.Path | str) -> dict[str, Any]:
    """Measure the retention-window contract from ``root`` (static + twin)."""
    root = pathlib.Path(root)
    static, present = _static(root)
    if not present or not static.get("available"):
        return {
            "available": False,
            "root": str(root),
            "sources": {"reasoning": REASONING_SOURCE},
            "flags": {"dep060": True, "dep061": True},
        }
    try:
        measured = _measure()
        error = None
    except Exception as exc:  # noqa: BLE001 - a broken calibrator renders as a broken panel
        measured = {}
        error = f"{type(exc).__name__}: {exc}"

    contract = _contract(static, measured) if measured else {}
    dep060_contract = {
        k: v for k, v in contract.items() if k != "estimator_floor_reportable"
    }
    flags = {
        "dep060": bool(error) or not contract or not all(dep060_contract.values()),
        # DEP-061: open while a perfectly calibrated predictor sits on the
        # WELL_CALIBRATED boundary and one failure leaves the band.
        "dep061": bool(error)
        or measured.get("estimator", {}).get("max_ece_of_a_perfect_predictor") == 0.05,
    }
    return {
        "available": True,
        "root": str(root),
        "measured_by": "ast+twin",
        "sources": {"reasoning": REASONING_SOURCE},
        "static": static,
        "measured": measured,
        "contract": contract,
        "contract_held": sum(1 for v in contract.values() if v),
        "contract_total": len(contract),
        "error": error,
        "flags": flags,
    }
