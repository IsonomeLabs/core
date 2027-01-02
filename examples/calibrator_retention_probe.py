"""Probe: retention regimes in ``ConfidenceCalibrator`` (direction 13).

Question: the calibrator keeps two stores — ``_bins`` (per-bin count/correct,
never decayed, unbounded) and ``_predictions`` (``deque(maxlen=window_size)``,
default 200).  ``compute_ece()``, ``compute_mce()``, ``compute_bias()``,
``calibrate_confidence()`` and ``reliability_diagram`` all read ``_bins``.

The probe measures, without touching the framework:

* A — which store each metric reads, and how the window is serialized;
* B — the direction-12 stream (5 failures, then 250 successes): the all-time
  ECE and what the 200-window says about the same 255 outcomes;
* C — detection delay: a well-calibrated calibrator of lifetime N, then a
  regime change (every outcome a failure).  Outcomes until ECE > 0.15
  (the delegation gate's MODERATE→OVERCONFIDENT boundary) and until
  ``is_overconfident`` for the all-time estimator, a 200-window estimator and
  an exponentially decayed estimator (tau = 200), plus a Bernoulli CUSUM alarm;
* D — what a ``DelegationGate`` does with each estimator: outcomes until the
  mode flips and until a MODERATE-risk action flips EXECUTE → DELEGATE;
* E — recovery: after the bad regime ends, outcomes until ECE <= 0.05
  (WELL_CALIBRATED) for each estimator;
* F — restart: ``to_dict``/``from_dict`` keeps both stores, so the poisoned
  all-time counts (and the guard's lifetime ``total_predictions``) survive.

Run: ``python examples/calibrator_retention_probe.py`` (~10 s, read-only).
"""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import logging
import math
import textwrap
from collections import deque
from typing import Any

from isonome.cognition.reasoning import ConfidenceCalibrator
from isonome.praxis.delegation import DelegationDecision, DelegationGate, DelegationMode

CONF = 0.9  # the confidence every stream below records at
NUM_BINS = 10


# ---------------------------------------------------------------------------
# streams
# ---------------------------------------------------------------------------


def _feed(cal: ConfidenceCalibrator, n: int, accuracy: float) -> None:
    """Feed ``n`` outcomes at predicted 0.9 with the given empirical accuracy."""
    for i in range(n):
        cal.record(CONF, (i % 10) < round(accuracy * 10))


def _warm(n: int) -> ConfidenceCalibrator:
    cal = ConfidenceCalibrator(num_bins=NUM_BINS, window_size=200)
    _feed(cal, n, accuracy=0.9)
    return cal


# ---------------------------------------------------------------------------
# probe-local estimators over the same outcome stream
# ---------------------------------------------------------------------------


def _bin_of(c: float, num_bins: int = NUM_BINS) -> int:
    return min(int(c * num_bins), num_bins - 1)


class WindowEstimator:
    """ECE/bias over the most recent ``window`` outcomes (what a window would give).

    ``midpoint=True`` scores each bin against its midpoint (what the framework's
    ``CalibrationBin.avg_confidence`` does); ``False`` against the mean recorded
    confidence (the textbook ECE).
    """

    def __init__(
        self, window: int = 200, num_bins: int = NUM_BINS, *, midpoint: bool = True
    ) -> None:
        self.window = window
        self.num_bins = num_bins
        self.midpoint = midpoint
        self.items: deque[tuple[float, bool]] = deque()
        self.count = [0] * num_bins
        self.correct = [0] * num_bins
        self.conf = [0.0] * num_bins

    def record(self, c: float, ok: bool) -> None:
        b = _bin_of(c, self.num_bins)
        self.items.append((c, ok))
        self.count[b] += 1
        self.correct[b] += 1 if ok else 0
        self.conf[b] += c
        if len(self.items) > self.window:
            c0, ok0 = self.items.popleft()
            b0 = _bin_of(c0, self.num_bins)
            self.count[b0] -= 1
            self.correct[b0] -= 1 if ok0 else 0
            self.conf[b0] -= c0

    def _conf(self, i: int, n: int) -> float:
        if self.midpoint:
            return (i + 0.5) / self.num_bins
        return self.conf[i] / n

    def ece(self) -> float:
        total = sum(self.count)
        if total == 0:
            return 0.0
        e = 0.0
        for i, n in enumerate(self.count):
            if n:
                e += (n / total) * abs(self.correct[i] / n - self._conf(i, n))
        return e

    def bias(self) -> float:
        total = sum(self.count)
        if total == 0:
            return 0.0
        e = 0.0
        for i, n in enumerate(self.count):
            if n:
                e += (n / total) * (self._conf(i, n) - self.correct[i] / n)
        return e


class DecayedEstimator:
    """ECE/bias with exponential forgetting, half-life ``tau`` outcomes."""

    def __init__(
        self, tau: float = 200.0, num_bins: int = NUM_BINS, *, midpoint: bool = True
    ) -> None:
        self.alpha = math.exp(-1.0 / tau)
        self.num_bins = num_bins
        self.midpoint = midpoint
        self.weight = [0.0] * num_bins
        self.correct = [0.0] * num_bins
        self.conf = [0.0] * num_bins
        self.seen = 0

    def record(self, c: float, ok: bool) -> None:
        a = self.alpha
        for i in range(self.num_bins):
            self.weight[i] *= a
            self.correct[i] *= a
            self.conf[i] *= a
        b = _bin_of(c, self.num_bins)
        self.weight[b] += 1.0
        self.correct[b] += 1.0 if ok else 0.0
        self.conf[b] += c
        self.seen += 1

    def n_eff(self) -> float:
        s = sum(self.weight)
        sq = sum(w * w for w in self.weight)
        return (s * s / sq) if sq else 0.0

    def _conf(self, i: int, w: float) -> float:
        if self.midpoint:
            return (i + 0.5) / self.num_bins
        return self.conf[i] / w

    def ece(self) -> float:
        total = sum(self.weight)
        if total == 0:
            return 0.0
        e = 0.0
        for i, w in enumerate(self.weight):
            if w > 1e-12:
                e += (w / total) * abs(self.correct[i] / w - self._conf(i, w))
        return e

    def bias(self) -> float:
        total = sum(self.weight)
        if total == 0:
            return 0.0
        e = 0.0
        for i, w in enumerate(self.weight):
            if w > 1e-12:
                e += (w / total) * (self._conf(i, w) - self.correct[i] / w)
        return e


class CusumAlarm:
    """Bernoulli CUSUM on the miss rate: p0 = 0.1, p1 = 0.8, h = log(19)."""

    def __init__(self, p0: float = 0.1, p1: float = 0.8, alpha: float = 0.01) -> None:
        self.llr_miss = math.log(p1 / p0)
        self.llr_hit = math.log((1.0 - p1) / (1.0 - p0))
        self.h = math.log(0.95 / alpha)
        self.s = 0.0
        self.alarm = False

    def record(self, ok: bool) -> bool:
        self.s = max(0.0, self.s + (self.llr_hit if ok else self.llr_miss))
        if self.s >= self.h:
            self.alarm = True
        return self.alarm


class WindowedCalibrator(ConfidenceCalibrator):
    """Probe-local calibrator whose metrics read the prediction window.

    Pre-fix twin: this is what DEP-060 asked the production class to become.
    Kept so the instrument that measured the defect can still measure the
    hand-built estimator next to the production one.
    """

    def compute_ece(self) -> float:  # type: ignore[override]
        est = WindowEstimator(
            window=self._predictions.maxlen or 200,
            num_bins=len(self._bins),
            midpoint=True,
        )
        for c, ok in self._predictions:
            est.record(c, ok)
        return est.ece()

    def compute_bias(self) -> float:  # type: ignore[override]
        est = WindowEstimator(
            window=self._predictions.maxlen or 200,
            num_bins=len(self._bins),
            midpoint=True,
        )
        for c, ok in self._predictions:
            est.record(c, ok)
        return est.bias()


class LifetimeCalibrator(ConfidenceCalibrator):
    """The pre-fix estimator as a twin: lifetime histogram, lifetime guard.

    Ignores the ``window=`` argument (so the gate's windowed read falls back
    to the lifetime histogram) and reports ``n_eff == total_predictions``.
    It is the control arm of cell D: the same stream, the old estimator.
    """

    def compute_ece(self, window: int | bool | None = None) -> float:  # type: ignore[override]
        return super().compute_ece()

    def compute_bias(self, window: int | bool | None = None) -> float:  # type: ignore[override]
        return super().compute_bias()

    @property
    def n_eff(self) -> int:
        return self.total_predictions


# ---------------------------------------------------------------------------
# A — surface: which store each metric reads
# ---------------------------------------------------------------------------


def _source_of(obj: Any, name: str) -> str:
    """Source of one method of a class (dedented so it parses on its own)."""
    text = inspect.getsource(obj)
    try:
        tree = ast.parse(textwrap.dedent(text))
    except SyntaxError:  # pragma: no cover - defensive
        return text
    body = tree.body
    if len(body) == 1 and isinstance(body[0], ast.ClassDef):
        body = body[0].body
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            return ast.get_source_segment(textwrap.dedent(text), node) or text
    return text


def _attrs_used(obj: Any, method: str) -> set[str]:
    """Every ``self.<attr>`` name a method reads or writes (AST, not substring)."""
    src = _source_of(obj, method)
    try:
        tree = ast.parse(textwrap.dedent(src))
    except SyntaxError:  # pragma: no cover - defensive
        return set()
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Name):
            names.add(node.id)
    return names


def surface_cell() -> dict[str, Any]:
    from isonome.cognition.reasoning import CalibrationBin

    metrics = {}
    for name in (
        "compute_ece",
        "compute_mce",
        "compute_bias",
        "calibrate_confidence",
    ):
        used = _attrs_used(ConfidenceCalibrator, name)
        metrics[name] = {
            "reads_bins": "_bins" in used,
            "reads_predictions": "_predictions" in used,
            "calls_window_helper": "_window_bins" in used,
        }
    rd_src = _attrs_used(ConfidenceCalibrator, "reliability_diagram")

    # every method in the class, and which store it touches (AST attribute names)
    methods = sorted(
        {
            node.name
            for node in ast.walk(ast.parse(inspect.getsource(ConfidenceCalibrator)))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        - {"__repr__", "__str__"}
    )
    readers_pred = sorted(
        name
        for name in methods
        if "_predictions" in _attrs_used(ConfidenceCalibrator, name)
    )
    readers_bins = sorted(
        name for name in methods if "_bins" in _attrs_used(ConfidenceCalibrator, name)
    )

    cal = _warm(10)
    payload = cal.to_dict()
    bin_fields = (
        sorted(CalibrationBin.__dataclass_fields__)
        if hasattr(CalibrationBin, "__dataclass_fields__")
        else sorted(vars(cal._bins[0]))
    )
    return {
        "window_size_default": cal._predictions.maxlen,
        "bins": len(cal._bins),
        "bin_fields": bin_fields,
        "metrics": metrics,
        "reliability_diagram_reads_bins": "_bins" in rd_src,
        "methods_reading_predictions": readers_pred,
        "methods_reading_bins": readers_bins,
        "total_predictions_after_10_records": cal.total_predictions,
        "serialized_keys": sorted(payload),
        "serialized_predictions_len": len(payload["predictions"]),
        "serialized_bin_counts": [b["count"] for b in payload["bins"]],
        "window_is_read_by_any_metric": any(
            m["reads_predictions"] or m["calls_window_helper"] for m in metrics.values()
        ),
        "bins_have_no_time_field": "created_at" not in bin_fields
        and "timestamp" not in bin_fields
        and "last_seen" not in bin_fields,
        "bins_have_no_decay": all(
            not name for name in bin_fields if "decay" in name or "weight" in name
        ),
    }


# ---------------------------------------------------------------------------
# B — the direction-12 stream: 5 failures, then 250 successes
# ---------------------------------------------------------------------------


def drift_cell() -> dict[str, Any]:
    cal = ConfidenceCalibrator(num_bins=NUM_BINS, window_size=200)
    _feed(cal, 5, accuracy=0.0)
    _feed(cal, 250, accuracy=1.0)

    mid = WindowEstimator(window=200, num_bins=NUM_BINS, midpoint=True)
    mean = WindowEstimator(window=200, num_bins=NUM_BINS, midpoint=False)
    stream = [(CONF, False)] * 5 + [(CONF, True)] * 250
    for c, ok in stream:
        mid.record(c, ok)
        mean.record(c, ok)

    return {
        "total_predictions": cal.total_predictions,
        "bin_total": sum(b.count for b in cal._bins),
        "window_len": len(cal._predictions),
        "window_all_successes": all(ok for _, ok in cal._predictions),
        "all_time_ece": round(cal.compute_ece(), 6),
        "all_time_bias": round(cal.compute_bias(), 6),
        "all_time_overconfident": cal.is_overconfident,
        "all_time_underconfident": cal.is_underconfident,
        "window_mid_ece": round(mid.ece(), 6),
        "window_mid_bias": round(mid.bias(), 6),
        "window_mean_ece": round(mean.ece(), 6),
        "window_mean_bias": round(mean.bias(), 6),
        "window_says_underconfident": mean.bias() < -0.05,
        "window_mid_bias_sits_on_the_threshold": mid.bias() == -0.05,
        "two_stores_disagree_about_bias": abs(mean.bias() - cal.compute_bias()) > 0.05,
        "all_time_declares_well_calibrated": cal.compute_ece() <= 0.05,
        "window_mid_ece_repr": repr(mid.ece()),
        "window_mid_declares_well_calibrated": mid.ece() <= 0.05,
        "window_mean_declares_well_calibrated": mean.ece() <= 0.05,
    }


# ---------------------------------------------------------------------------
# C — detection delay after a regime change
# ---------------------------------------------------------------------------


def _estimators() -> dict[str, Any]:
    """The four probe-local estimators: window / decayed x midpoint / mean."""
    return {
        "window_mid": WindowEstimator(window=200, num_bins=NUM_BINS, midpoint=True),
        "window_mean": WindowEstimator(window=200, num_bins=NUM_BINS, midpoint=False),
        "decayed_mid": DecayedEstimator(tau=200.0, num_bins=NUM_BINS, midpoint=True),
        "decayed_mean": DecayedEstimator(tau=200.0, num_bins=NUM_BINS, midpoint=False),
    }


def _delay_for(lifetime: int, max_outcomes: int | None = None) -> dict[str, Any]:
    max_outcomes = max_outcomes or max(2000, 4 * lifetime)
    cal = _warm(lifetime)
    ests = _estimators()
    cusum = CusumAlarm()
    for i in range(lifetime):
        ok = (i % 10) < 9
        for e in ests.values():
            e.record(CONF, ok)
        cusum.record(ok)

    keys = ["all_time_ece", "all_time_bias", "cusum"] + [f"{n}_ece" for n in ests]
    delay: dict[str, int | None] = {k: None for k in keys}
    before = {
        "all_time_ece": round(cal.compute_ece(), 6),
        "all_time_bias": round(cal.compute_bias(), 6),
        **{f"{n}_ece": round(e.ece(), 6) for n, e in ests.items()},
        **{f"{n}_bias": round(e.bias(), 6) for n, e in ests.items()},
    }
    n_eff_at_alarm = None
    for k in range(1, max_outcomes + 1):
        cal.record(CONF, False)
        for e in ests.values():
            e.record(CONF, False)
        cusum.record(False)
        if delay["all_time_ece"] is None and cal.compute_ece() > 0.15:
            delay["all_time_ece"] = k
        if delay["all_time_bias"] is None and cal.is_overconfident:
            delay["all_time_bias"] = k
        for name, e in ests.items():
            key = f"{name}_ece"
            if delay[key] is None and e.ece() > 0.15:
                delay[key] = k
                if name == "decayed_mean":
                    n_eff_at_alarm = round(e.n_eff(), 1)
        if delay["cusum"] is None and cusum.alarm:
            delay["cusum"] = k
        if all(v is not None for v in delay.values()):
            break

    return {
        "lifetime": lifetime,
        "before": before,
        "delay": delay,
        "decayed_mean_n_eff_at_ece_alarm": n_eff_at_alarm,
        "decayed_effective_sample_size": round(
            (1.0 + ests["decayed_mean"].alpha) / (1.0 - ests["decayed_mean"].alpha), 1
        ),
        "all_time_delay_fraction_of_lifetime": (
            round(delay["all_time_ece"] / lifetime, 4)
            if delay["all_time_ece"]
            else None
        ),
        "all_time_delay_over_window": (
            round(delay["all_time_ece"] / 200.0, 2) if delay["all_time_ece"] else None
        ),
    }


def delay_cell() -> dict[str, Any]:
    lifetimes = (50, 200, 1000, 5000)
    rows = {f"N{n}": _delay_for(n) for n in lifetimes}
    keys = list(next(iter(rows.values()))["delay"])

    def _growth(key: str, base: str = "N200") -> float:
        first = rows[base]["delay"][key]
        last = rows["N5000"]["delay"][key]
        return round(last / first, 2) if first and last else 0.0

    return {
        "rows": rows,
        "delay_growth_N200_to_N5000": {key: _growth(key) for key in keys},
        "flat_delay_estimators": [key for key in keys if _growth(key) <= 1.5],
        "all_time_delay_fraction_of_lifetime": {
            key: row["all_time_delay_fraction_of_lifetime"] for key, row in rows.items()
        },
    }


# ---------------------------------------------------------------------------
# D — the delegation gate under each estimator
# ---------------------------------------------------------------------------


def _action(risk: int = 2) -> Any:
    from isonome.praxis.orchestrator import Action, ActionRisk

    return Action(description="probe action", tool_name="probe", risk=ActionRisk(risk))


def _gate_flip(cal: Any, lifetime: int, max_outcomes: int = 4000) -> dict[str, Any]:
    gate = DelegationGate(calibrator=cal)
    action = _action(2)  # MODERATE
    before = {
        "mode": gate.compute_calibration_mode().name,
        "decision": gate.check(action).name,
        "ece": round(cal.compute_ece(), 6),
    }
    ece_flip = mode_flip = decision_flip = threshold_flip = None
    for k in range(1, max_outcomes + 1):
        cal.record(CONF, False)
        if ece_flip is None and cal.compute_ece() > gate.ece_threshold:
            ece_flip = k
        if (
            mode_flip is None
            and gate.compute_calibration_mode() is not DelegationMode.MODERATE
        ):
            mode_flip = k
        if decision_flip is None and gate.check(action) is DelegationDecision.DELEGATE:
            decision_flip = k
        if threshold_flip is None and gate.overconfident_risk_threshold != 2.0:
            threshold_flip = k
        if all(
            v is not None for v in (ece_flip, mode_flip, decision_flip, threshold_flip)
        ):
            break
    after = {
        "mode": gate.compute_calibration_mode().name,
        "decision": gate.check(action).name,
        "ece": round(cal.compute_ece(), 6),
        "risk_threshold": round(gate.overconfident_risk_threshold, 3),
        "predictions": cal.total_predictions,
    }
    return {
        "lifetime": lifetime,
        "before": before,
        "after": after,
        "outcomes_to_ece_over_threshold": ece_flip,
        "outcomes_to_mode_flip": mode_flip,
        "outcomes_to_decision_flip": decision_flip,
        "outcomes_to_risk_threshold_move": threshold_flip,
    }


def gate_cell() -> dict[str, Any]:
    lifetime = 1000
    prod = _warm(lifetime)
    legacy = LifetimeCalibrator(num_bins=NUM_BINS, window_size=200)
    _feed(legacy, lifetime, accuracy=0.9)
    prod_row = _gate_flip(prod, lifetime)
    legacy_row = _gate_flip(legacy, lifetime)

    # delay vs lifetime for the production (windowed) gate: flat or N/8?
    by_lifetime = {
        f"N{n}": _gate_flip(_warm(n), n)["outcomes_to_decision_flip"]
        for n in (200, 1000, 5000)
    }

    # guard: a full lifetime history and an empty window
    empty = ConfidenceCalibrator(num_bins=NUM_BINS, window_size=200)
    _feed(empty, 500, accuracy=0.9)
    empty._predictions.clear()
    empty_gate = DelegationGate(calibrator=empty)
    legacy_empty = LifetimeCalibrator(num_bins=NUM_BINS, window_size=200)
    _feed(legacy_empty, 500, accuracy=0.9)
    legacy_empty._predictions.clear()
    legacy_empty_gate = DelegationGate(calibrator=legacy_empty)
    guard = {
        "total_predictions": empty.total_predictions,
        "window_len": empty.n_eff,
        "production_mode": empty_gate.compute_calibration_mode().name,
        "production_passes_guard": empty.n_eff >= empty_gate.min_predictions,
        "windowed_ece_on_empty_window": round(empty.compute_ece(window=True), 6),
        "legacy_mode": legacy_empty_gate.compute_calibration_mode().name,
        "legacy_passes_guard": legacy_empty.total_predictions
        >= legacy_empty_gate.min_predictions,
        "legacy_lifetime_ece": round(legacy_empty.compute_ece(), 6),
    }
    return {
        "lifetime": lifetime,
        "legacy_estimator_gate": legacy_row,
        "production_gate": prod_row,
        "outcomes_to_mode_flip_by_lifetime": by_lifetime,
        "decision_flip_ratio": (
            round(
                legacy_row["outcomes_to_decision_flip"]
                / prod_row["outcomes_to_decision_flip"],
                1,
            )
            if legacy_row["outcomes_to_decision_flip"]
            and prod_row["outcomes_to_decision_flip"]
            else None
        ),
        "lifetime_guard_ignores_window": guard,
    }


# ---------------------------------------------------------------------------
# E — recovery after the bad regime ends
# ---------------------------------------------------------------------------


def _recovery(lifetime: int) -> dict[str, Any]:
    cal = _warm(lifetime)
    win = WindowEstimator(window=200, num_bins=NUM_BINS)
    dec = DecayedEstimator(tau=200.0, num_bins=NUM_BINS)
    for i in range(lifetime):
        ok = (i % 10) < 9
        win.record(CONF, ok)
        dec.record(CONF, ok)
    # bad regime long enough for each estimator to cross 0.15
    for _ in range(max(400, int(0.4 * lifetime))):
        cal.record(CONF, False)
        win.record(CONF, False)
        dec.record(CONF, False)
    poisoned = {
        "all_time_ece": round(cal.compute_ece(), 6),
        "window_ece": round(win.ece(), 6),
        "decayed_ece": round(dec.ece(), 6),
    }
    hit: dict[str, int | None] = {"all_time": None, "window": None, "decayed": None}
    at_2000 = None
    for k in range(1, max(2000, 4 * lifetime) + 1):
        ok = (k % 10) < 9
        cal.record(CONF, ok)
        win.record(CONF, ok)
        dec.record(CONF, ok)
        if hit["all_time"] is None and cal.compute_ece() <= 0.05:
            hit["all_time"] = k
        if hit["window"] is None and win.ece() <= 0.05:
            hit["window"] = k
        if hit["decayed"] is None and dec.ece() <= 0.05:
            hit["decayed"] = k
        if k == 2000:
            at_2000 = round(cal.compute_ece(), 6)
        if all(v is not None for v in hit.values()):
            break
    return {
        "lifetime": lifetime,
        "poisoned": poisoned,
        "outcomes_to_well_calibrated": hit,
        "horizon_outcomes": max(2000, 4 * lifetime),
        "all_time_ece_at_2000": at_2000,
        "all_time_ece_at_horizon": round(cal.compute_ece(), 6),
        "all_time_recovery_over_lifetime": (
            round(hit["all_time"] / lifetime, 3) if hit["all_time"] else None
        ),
    }


def recovery_cell() -> dict[str, Any]:
    return {f"N{n}": _recovery(n) for n in (200, 1000, 5000)}


# ---------------------------------------------------------------------------
# F — restart: both stores are serialized
# ---------------------------------------------------------------------------


def restart_cell() -> dict[str, Any]:
    cal = _warm(1000)
    _feed(cal, 300, accuracy=0.0)  # poison: 300 failures after 1000 good
    payload = cal.to_dict()
    restored = ConfidenceCalibrator.from_dict(payload)
    gate = DelegationGate(calibrator=restored)
    return {
        "before": {
            "ece": round(cal.compute_ece(), 6),
            "bias": round(cal.compute_bias(), 6),
            "overconfident": cal.is_overconfident,
        },
        "after_restart": {
            "ece": round(restored.compute_ece(), 6),
            "bias": round(restored.compute_bias(), 6),
            "overconfident": restored.is_overconfident,
            "total_predictions": restored.total_predictions,
            "window_len": len(restored._predictions),
            "mode": gate.compute_calibration_mode().name,
            "decision_moderate": gate.check(_action(2)).name,
        },
        "bins_survive_restart": sum(b.count for b in restored._bins) == 1300,
        "window_survives_restart": len(restored._predictions) == 200,
        "ece_survives_restart": abs(restored.compute_ece() - cal.compute_ece()) < 1e-12,
        "n_eff_before_restart": cal.n_eff,
        "n_eff_after_restart": restored.n_eff,
        "window_ece_survives_restart": abs(
            restored.compute_ece(window=True) - cal.compute_ece(window=True)
        )
        < 1e-12,
        "poison_survives_restart": restored.is_overconfident
        and gate.compute_calibration_mode().name != "MODERATE",
        "payload_bytes": len(json.dumps(payload)),
    }


# ---------------------------------------------------------------------------
# G — the estimator is a histogram: its midpoint bias is a floor
# ---------------------------------------------------------------------------


def quantization_cell() -> dict[str, Any]:
    from isonome.praxis.delegation import DelegationGate

    cal = ConfidenceCalibrator(num_bins=NUM_BINS, window_size=200)
    _feed(cal, 1000, accuracy=0.9)  # perfectly calibrated at conf 0.9
    gate = DelegationGate(calibrator=cal)
    perfect = {
        "ece": round(cal.compute_ece(), 6),
        "mce": round(cal.compute_mce(), 6),
        "bias": round(cal.compute_bias(), 6),
        "mode": gate.compute_calibration_mode().name,
        "is_overconfident": cal.is_overconfident,
    }
    one_more = None
    for k in range(1, 10):
        cal.record(CONF, False)
        if (
            one_more is None
            and gate.compute_calibration_mode().name != "WELL_CALIBRATED"
        ):
            one_more = k
    after_one = {
        "ece": round(cal.compute_ece(), 6),
        "mode": gate.compute_calibration_mode().name,
        "decision_moderate": gate.check(_action(2)).name,
    }

    # accuracy equal to the bin midpoint: the only way ECE reaches 0 on one bin
    optimal = ConfidenceCalibrator(num_bins=NUM_BINS)
    for i in range(400):
        optimal.record(CONF, (i % 20) < 19)  # 95% accuracy in bin 9 (midpoint 0.95)
    at_midpoint = {
        "ece": round(optimal.compute_ece(), 6),
        "bias": round(optimal.compute_bias(), 6),
    }

    # sweep: perfectly calibrated at conf c, c from 0.51 to 0.99
    sweep = {}
    for c in (0.51, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99):
        s = ConfidenceCalibrator(num_bins=NUM_BINS)
        hits = round(c * 100)
        for i in range(200):
            s.record(c, (i % 100) < hits)
        sweep[f"{c:.2f}"] = round(s.compute_ece(), 4)

    exact = ConfidenceCalibrator(num_bins=NUM_BINS)
    _feed(exact, 1000, accuracy=0.9)
    knife_edge = {
        "ece_repr": repr(exact.compute_ece()),
        "well_calibrated": exact.compute_ece() <= 0.05,
        "equal_to_0_05": exact.compute_ece() == 0.05,
    }

    return {
        "perfect_at_0.9": perfect,
        "perfect_ece_float_knife_edge": knife_edge,
        "outcomes_to_leave_WELL_CALIBRATED": one_more,
        "after_extra_failures": after_one,
        "accuracy_at_bin_midpoint": at_midpoint,
        "ece_sweep_perfectly_calibrated": sweep,
        "max_ece_of_a_perfect_predictor": round(max(sweep.values()), 4),
        "gate_ece_threshold": DelegationGate(calibrator=cal).ece_threshold,
        "well_calibrated_boundary": 0.05,
        "floor_equals_half_bin_width": round(0.05 == 0.5 / NUM_BINS, 1),
    }


def window_behaviour_cell() -> dict[str, Any]:
    """Does the windowed path exist, read the window, and agree with the probe?

    DEP-060 fix measurement: ``compute_ece(window=True)`` / ``compute_bias(
    window=True)`` over ``_predictions``, ``n_eff`` as its sample size, the
    same midpoint convention as the lifetime path, exact agreement below one
    window, and equality with the probe-local ``WindowEstimator``.
    """
    cal = ConfidenceCalibrator(num_bins=NUM_BINS, window_size=200)
    _feed(cal, 5, accuracy=0.0)
    _feed(cal, 250, accuracy=1.0)

    short = ConfidenceCalibrator(num_bins=NUM_BINS, window_size=200)
    _feed(short, 10, accuracy=0.9)

    capped = ConfidenceCalibrator(num_bins=NUM_BINS, window_size=50)
    _feed(capped, 200, accuracy=0.9)

    est = WindowEstimator(window=200, num_bins=NUM_BINS, midpoint=True)
    for c, ok in cal._predictions:
        est.record(c, ok)

    return {
        "stream_window_len": cal.n_eff,
        "stream_total_predictions": cal.total_predictions,
        "lifetime_ece_5fail_250ok": round(cal.compute_ece(), 6),
        "window_ece_5fail_250ok": round(cal.compute_ece(window=True), 6),
        "lifetime_bias_5fail_250ok": round(cal.compute_bias(), 6),
        "window_bias_5fail_250ok": round(cal.compute_bias(window=True), 6),
        "window_differs_from_lifetime": cal.compute_ece(window=True)
        != cal.compute_ece(),
        "window_ece_equals_probe_estimator": cal.compute_ece(window=True) == est.ece(),
        "window_bias_equals_probe_estimator": cal.compute_bias(window=True)
        == est.bias(),
        "short_window_equals_lifetime": short.compute_ece(window=True)
        == short.compute_ece(),
        "short_bias_equals_lifetime": short.compute_bias(window=True)
        == short.compute_bias(),
        "n_eff_short": short.n_eff,
        "n_eff_caps_at_window": capped.n_eff,
        "window_size_of_capped": capped.window_size,
        "n_eff_is_not_total_predictions": capped.n_eff != capped.total_predictions,
        "state_window_n_eff": cal.calibration_state(window=True)["n_eff"],
        "state_window_ece": round(cal.calibration_state(window=True)["ece"], 6),
        "state_window_bias": round(cal.calibration_state(window=True)["bias"], 6),
        "state_lifetime_n_eff": cal.calibration_state()["n_eff"],
        "state_matches_metrics": cal.calibration_state(window=True)["ece"]
        == cal.compute_ece(window=True)
        and cal.calibration_state(window=True)["bias"] == cal.compute_bias(window=True),
        "window_k_reads_last_k": cal.compute_ece(window=10)
        == ConfidenceCalibrator.from_dict(cal.to_dict()).compute_ece(window=10),
    }


def run() -> dict[str, Any]:
    return {
        "A_surface": surface_cell(),
        "A_window": window_behaviour_cell(),
        "B_drift": drift_cell(),
        "C_delay": delay_cell(),
        "D_gate": gate_cell(),
        "E_recovery": recovery_cell(),
        "F_restart": restart_cell(),
        "G_quantization": quantization_cell(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    parser.add_argument("--cell", default="", help="one cell letter, e.g. C")
    args = parser.parse_args()

    logging.disable(logging.CRITICAL)
    result = run()
    if args.cell:
        key = next(k for k in result if k.startswith(args.cell))
        result = {key: result[key]}

    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return

    for cell, data in result.items():
        print(f"\n== {cell}")
        print(json.dumps(data, indent=2, default=str))


if __name__ == "__main__":
    main()
