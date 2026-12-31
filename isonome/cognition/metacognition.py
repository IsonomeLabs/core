"""Metacognitive profiling — measuring what the agent knows about its own knowing.

Confidence calibration (ECE) answers one narrow question: "when the agent
says 0.8, is it right 80% of the time?"  Research on metacognition
(Oliveira 2026 "The Metacognitive Probe"; Cacioli 2026, signal-detection
account of metacognitive sensitivity) shows that calibration is only one of
five dissociable dimensions.  A system can be perfectly calibrated and still
fail to notice that it does not know something.

This module implements a probe that scores five dimensions on a 0-100 scale:

    T1-CC  calibration
        Standard confidence calibration, from the underlying
        ConfidenceCalibrator:  score = 100 * (1 - ECE).

    T2-EV  epistemic vigilance
        Can confidence *rank* correct answers above incorrect ones?
        Type-2 sensitivity measured as the area under the type-2 ROC curve
        (meta-AUC), computed with the Mann-Whitney rank statistic over
        (confidence, correct) pairs.  meta-AUC = 0.5 means confidence
        carries no information about correctness.
            score = 100 * clip(2 * (meta_auc - 0.5), 0, 1)

    T3-KB  knowledge boundary
        Does the agent know what it does not know?  Each boundary probe is
        a binary self-report ("I know this" / "I do not") paired with the
        ground-truth outcome.  The claim "I know" is treated as a positive
        prediction of correctness, scored with balanced accuracy so that a
        lazy always-"I know" policy cannot score well on an easy set:
            score = 100 * (sensitivity + specificity) / 2

    T4-CR  calibration range
        Can the agent predict which *kinds* of task are hard?  Trials are
        grouped by task_type; the Spearman rank correlation between a
        task type's mean confidence and its observed accuracy is the range
        resolution.  Requires at least three task types:
            score = 100 * clip(rho, 0, 1)

    T5-RCV reasoning-chain validation
        When the agent inspects its own intermediate steps (chain_flag marks
        "I found a flaw in my chain"), does that flag agree with the final
        outcome?  Scored as the agreement rate between the flag and failure:
            score = 100 * P(flag == not correct)

Any dimension without enough data returns ``None`` rather than a fabricated
number — the profile reports ``available`` dimensions explicitly.

Advisory use: ``MetacognitiveProfile.below_threshold()`` lists the dimensions
that are weak enough that the agent should ask for help (delegation) or
deliberate further, and ``weak_dimensions()`` returns the same list with
scores so a consumer can grade *how* weak (iter-036).  The probe does not gate
actions by itself; the opt-in consumer is
``praxis.delegation.DelegationGate.set_metacognitive_profile()`` (iter-035),
which escalates delegation when a structural dimension (epistemic_vigilance /
knowledge_boundary / chain_validation) is below threshold.
``IsonomeAgent.tick()`` refreshes that profile each tick.

Persistence (iter-036): ``MetacognitiveProbe.to_dict()`` / ``from_dict()``
round-trip the trial window, boundary probes and embedded calibrator, so a
restarted process is not structurally blind for its first ``MIN_SAMPLES``
trials.  ``MetacognitiveProfile.to_dict()`` / ``from_dict()`` persist the
last snapshot (rounded to 2 decimals) for consumers that only need the score
vector.

Usage:
    probe = MetacognitiveProbe()
    for conf, ok, task in outcomes:
        probe.record_trial(conf, ok, task_type=task, chain_flag=None)
    probe.record_boundary(self_reported_known=True, correct=True)
    profile = probe.profile()
    profile.metacognition_index
    profile.below_threshold()
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

from isonome.cognition.reasoning import ConfidenceCalibrator

__all__ = [
    "DIMENSIONS",
    "MetacognitiveProbe",
    "MetacognitiveProfile",
]

#: Canonical dimension names, in T1..T5 order.
DIMENSIONS: tuple[str, ...] = (
    "calibration",
    "epistemic_vigilance",
    "knowledge_boundary",
    "calibration_range",
    "chain_validation",
)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _average_ranks(values: list[float]) -> list[float]:
    """Rank values ascending, assigning tied values their average rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0  # ranks are 1-based
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs)
    dy = sum((y - my) ** 2 for y in ys)
    if dx <= 0.0 or dy <= 0.0:
        return None
    return num / math.sqrt(dx * dy)


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    return _pearson(_average_ranks(xs), _average_ranks(ys))


@dataclass(frozen=True)
class MetacognitiveProfile:
    """Five-dimensional metacognitive snapshot (all scores 0-100 or None)."""

    calibration: float | None = None
    epistemic_vigilance: float | None = None
    knowledge_boundary: float | None = None
    calibration_range: float | None = None
    chain_validation: float | None = None

    trials: int = 0
    boundary_probes: int = 0
    ece: float = 0.0
    meta_auc: float | None = None
    range_rho: float | None = None

    # ── Accessors ───────────────────────────────────────────────

    def score(self, dimension: str) -> float | None:
        """Score for a single dimension name, or None if unmeasured."""
        if dimension not in DIMENSIONS:
            raise KeyError(f"unknown metacognitive dimension: {dimension}")
        return getattr(self, dimension)

    @property
    def dimensions(self) -> dict[str, float | None]:
        """All five dimension scores keyed by name."""
        return {name: getattr(self, name) for name in DIMENSIONS}

    @property
    def available(self) -> dict[str, float]:
        """Only the dimensions that had enough data to be measured."""
        return {k: v for k, v in self.dimensions.items() if v is not None}

    @property
    def metacognition_index(self) -> float | None:
        """Mean of the measured dimensions; None if nothing is measured."""
        measured = self.available
        if not measured:
            return None
        return sum(measured.values()) / len(measured)

    @property
    def dissociation(self) -> float | None:
        """Within-profile spread between the best and worst measured dimension.

        A large spread means the agent's metacognitive competence is uneven:
        the Oliveira (2026) finding was a 47-point gap between a model's
        best and worst dimension.
        """
        measured = self.available
        if len(measured) < 2:
            return None
        return max(measured.values()) - min(measured.values())

    @property
    def weakest_dimension(self) -> str | None:
        measured = self.available
        if not measured:
            return None
        return min(measured, key=lambda k: measured[k])

    @property
    def strongest_dimension(self) -> str | None:
        measured = self.available
        if not measured:
            return None
        return max(measured, key=lambda k: measured[k])

    def weak_dimensions(
        self, threshold: float = 50.0
    ) -> list[tuple[str, float]]:
        """Measured dimensions under ``threshold`` with their scores.

        Weakest first.  This is the magnitude channel: ``below_threshold()``
        reports *membership* (which dimensions are weak), this reports *how*
        weak — a dimension at 5/100 is a different failure from one at 45/100
        and a consumer that only sees membership cannot tell them apart.

        Returns:
            List of ``(dimension, score)`` pairs sorted by score ascending.
        """
        weak = [(k, v) for k, v in self.available.items() if v < threshold]
        weak.sort(key=lambda kv: kv[1])
        return weak

    def below_threshold(self, threshold: float = 50.0) -> list[str]:
        """Measured dimensions scoring under ``threshold``, weakest first.

        Advisory only: a non-empty list is a signal that the agent should
        deliberate further or hand the task to a more capable delegated
        agent rather than act on its own confidence.
        """
        return [k for k, _ in self.weak_dimensions(threshold)]

    # ── Serialization ───────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimensions": {
                k: (round(v, 2) if v is not None else None)
                for k, v in self.dimensions.items()
            },
            "metacognition_index": (
                round(self.metacognition_index, 2)
                if self.metacognition_index is not None
                else None
            ),
            "dissociation": (
                round(self.dissociation, 2) if self.dissociation is not None else None
            ),
            "weakest_dimension": self.weakest_dimension,
            "strongest_dimension": self.strongest_dimension,
            "below_threshold": self.below_threshold(),
            "weak_dimension_scores": [
                [k, round(v, 2)] for k, v in self.weak_dimensions()
            ],
            "trials": self.trials,
            "boundary_probes": self.boundary_probes,
            "ece": round(self.ece, 4),
            "meta_auc": round(self.meta_auc, 4) if self.meta_auc is not None else None,
            "range_rho": (
                round(self.range_rho, 4) if self.range_rho is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MetacognitiveProfile:
        """Rebuild a profile from a :meth:`to_dict` payload.

        Accepts both the nested ``dimensions`` mapping written by ``to_dict``
        and flat keys (``{"calibration": 80, ...}``).  Unmeasured dimensions
        stay ``None`` — a payload without a dimension is *not* zero.

        The snapshot is a point-in-time reading: restoring it re-establishes
        the last known scores (so a gate that restarts does not fall back to
        UNCALIBRATED), but it cannot re-create the trial stream behind them.
        Use :meth:`MetacognitiveProbe.to_dict` for a lossless restore of the
        probe itself.
        """
        dims = data.get("dimensions")
        if not isinstance(dims, dict):
            dims = {}
        values: dict[str, float | None] = {}
        for name in DIMENSIONS:
            raw = dims.get(name, data.get(name))
            values[name] = float(raw) if raw is not None else None

        def _num(key: str, default: float | None) -> float | None:
            raw = data.get(key)
            return float(raw) if raw is not None else default

        return cls(
            **values,
            trials=int(data.get("trials", 0) or 0),
            boundary_probes=int(data.get("boundary_probes", 0) or 0),
            ece=_num("ece", 0.0) or 0.0,
            meta_auc=_num("meta_auc", None),
            range_rho=_num("range_rho", None),
        )


@dataclass
class _Trial:
    confidence: float
    correct: bool
    task_type: str | None = None
    chain_flag: bool | None = None


class MetacognitiveProbe:
    """Collects confidence outcomes and scores the five metacognitive dimensions.

    T1-CC and T2-EV read from the same (confidence, correct) stream, so a
    single ``record_trial`` call feeds both the calibration bins (through the
    embedded ConfidenceCalibrator) and the type-2 sensitivity ranking.
    """

    #: Minimum trials before a dimension is scored instead of returning None.
    MIN_SAMPLES = 10

    def __init__(
        self,
        num_bins: int = 10,
        window_size: int = 200,
        min_samples: int = MIN_SAMPLES,
    ) -> None:
        self._calibrator = ConfidenceCalibrator(
            num_bins=num_bins, window_size=window_size
        )
        self._window = window_size
        self._trials: deque[_Trial] = deque(maxlen=window_size)
        self._boundary: deque[tuple[bool, bool]] = deque(maxlen=window_size)
        self._min_samples = max(2, int(min_samples))

    # ── Recording ───────────────────────────────────────────────

    def record_trial(
        self,
        confidence: float,
        correct: bool,
        task_type: str | None = None,
        chain_flag: bool | None = None,
    ) -> None:
        """Record one outcome.

        Args:
            confidence: Self-reported confidence in [0, 1].
            correct: Ground-truth outcome for the trial.
            task_type: Optional task category, used by T4-CR (calibration range).
            chain_flag: Optional self-inspection verdict on the reasoning chain
                (True = "I found a flaw"), used by T5-RCV.
        """
        c = _clamp(float(confidence), 0.0, 1.0)
        self._trials.append(
            _Trial(
                confidence=c,
                correct=bool(correct),
                task_type=task_type,
                chain_flag=chain_flag,
            )
        )
        self._calibrator.record(c, bool(correct))

    def record_boundary_probe(self, self_reported_known: bool, correct: bool) -> None:
        """Record a knowledge-boundary probe ("do you know this?" vs reality).

        Args:
            self_reported_known: True if the agent claimed it knew the answer.
            correct: Ground-truth outcome for the answer it gave.
        """
        self._boundary.append((bool(self_reported_known), bool(correct)))

    # ── Raw statistics ──────────────────────────────────────────

    @property
    def trials(self) -> int:
        return len(self._trials)

    @property
    def boundary_probes(self) -> int:
        return len(self._boundary)

    @property
    def calibrator(self) -> ConfidenceCalibrator:
        """The embedded ConfidenceCalibrator (ECE, reliability diagram)."""
        return self._calibrator

    def meta_auc(self) -> float | None:
        """Type-2 ROC AUC: how well confidence ranks correct above incorrect.

        Mann-Whitney U statistic with average ranks for ties:
            AUC = (Σ rank(correct) - n_pos(n_pos+1)/2) / (n_pos * n_neg)
        Returns None when both classes are not present.
        """
        trials = list(self._trials)
        positives = [t for t in trials if t.correct]
        negatives = [t for t in trials if not t.correct]
        if not positives or not negatives:
            return None
        ranks = _average_ranks([t.confidence for t in trials])
        rank_sum_pos = sum(
            r for r, t in zip(ranks, trials) if t.correct
        )
        n_pos, n_neg = len(positives), len(negatives)
        auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
        return _clamp(auc, 0.0, 1.0)

    def knowledge_boundary_accuracy(self) -> float | None:
        """Balanced accuracy of the "I know" claim predicting correctness."""
        probes = list(self._boundary)
        if len(probes) < self._min_samples:
            return None
        claimed_known = [ok for known, ok in probes if known]
        claimed_unknown = [ok for known, ok in probes if not known]
        if not claimed_known or not claimed_unknown:
            return None
        sensitivity = sum(1 for ok in claimed_known if ok) / len(claimed_known)
        specificity = sum(1 for ok in claimed_unknown if not ok) / len(claimed_unknown)
        return (sensitivity + specificity) / 2.0

    def difficulty_ranking(self) -> float | None:
        """Spearman rho between per-task-type mean confidence and accuracy.

        Measures calibration *range*: whether the agent expects hard tasks
        to be hard.  Requires at least three task types with at least two
        trials each.
        """
        groups: dict[str, list[_Trial]] = defaultdict(list)
        for trial in self._trials:
            if trial.task_type is not None:
                groups[trial.task_type].append(trial)
        usable = {k: v for k, v in groups.items() if len(v) >= 2}
        if len(usable) < 3:
            return None
        names = sorted(usable)
        mean_conf = [
            sum(t.confidence for t in usable[n]) / len(usable[n]) for n in names
        ]
        mean_acc = [
            sum(1.0 for t in usable[n] if t.correct) / len(usable[n]) for n in names
        ]
        return _spearman(mean_conf, mean_acc)

    def chain_agreement(self) -> float | None:
        """Agreement rate between the chain self-check flag and actual failure."""
        flagged = [t for t in self._trials if t.chain_flag is not None]
        if len(flagged) < self._min_samples:
            return None
        agree = sum(1 for t in flagged if bool(t.chain_flag) == (not t.correct))
        return agree / len(flagged)

    # ── Dimension scores (0-100) ────────────────────────────────

    def _score_calibration(self) -> float | None:
        if self.trials < self._min_samples:
            return None
        return 100.0 * (1.0 - self._calibrator.compute_ece())

    def _score_vigilance(self) -> float | None:
        if self.trials < self._min_samples:
            return None
        auc = self.meta_auc()
        if auc is None:
            return None
        return 100.0 * _clamp(2.0 * (auc - 0.5), 0.0, 1.0)

    def _score_boundary(self) -> float | None:
        acc = self.knowledge_boundary_accuracy()
        if acc is None:
            return None
        return 100.0 * _clamp(acc, 0.0, 1.0)

    def _score_range(self) -> float | None:
        rho = self.difficulty_ranking()
        if rho is None:
            return None
        return 100.0 * _clamp(rho, 0.0, 1.0)

    def _score_chain(self) -> float | None:
        agreement = self.chain_agreement()
        if agreement is None:
            return None
        return 100.0 * _clamp(agreement, 0.0, 1.0)

    # ── Public API ──────────────────────────────────────────────

    def profile(self) -> MetacognitiveProfile:
        """Compute the current five-dimensional profile."""
        return MetacognitiveProfile(
            calibration=self._score_calibration(),
            epistemic_vigilance=self._score_vigilance(),
            knowledge_boundary=self._score_boundary(),
            calibration_range=self._score_range(),
            chain_validation=self._score_chain(),
            trials=self.trials,
            boundary_probes=self.boundary_probes,
            ece=self._calibrator.compute_ece(),
            meta_auc=self.meta_auc(),
            range_rho=self.difficulty_ranking(),
        )

    def summary(self) -> dict[str, Any]:
        """Compact report suitable for logs, dashboards, and event payloads."""
        return self.profile().to_dict()

    # ── Persistence ─────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize the probe's full state (trial window + calibrator).

        The profile is only as good as the data behind it: a restarted probe
        with an empty window returns ``None`` for every dimension until
        ``min_samples`` new trials arrive, so a consumer (e.g. the delegation
        gate) is structurally blind for its first ~10 outcomes.  Persisting
        the windows removes that blind period.
        """
        return {
            "window_size": self._window,
            "min_samples": self._min_samples,
            "calibrator": self._calibrator.to_dict(),
            "trials": [
                {
                    "confidence": t.confidence,
                    "correct": t.correct,
                    "task_type": t.task_type,
                    "chain_flag": t.chain_flag,
                }
                for t in self._trials
            ],
            "boundary": [[known, ok] for known, ok in self._boundary],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MetacognitiveProbe:
        """Restore a probe from :meth:`to_dict` output.

        The trial and boundary windows are copied verbatim (never replayed
        through ``record_trial``, which would double-count them in the
        calibrator).  If the calibrator payload is missing or unreadable the
        calibrator is rebuilt by replaying the trials, so the restored probe
        still scores the same dimensions.
        """
        window = int(data.get("window_size", 200) or 200)
        min_samples = int(data.get("min_samples", cls.MIN_SAMPLES) or cls.MIN_SAMPLES)
        probe = cls(window_size=window, min_samples=min_samples)

        calibrator_data = data.get("calibrator")
        restored_calibrator = False
        if isinstance(calibrator_data, dict):
            try:
                probe._calibrator = ConfidenceCalibrator.from_dict(calibrator_data)
                restored_calibrator = True
            except (KeyError, TypeError, ValueError, AttributeError):
                # Unreadable payload → fall back to replaying the trials.
                restored_calibrator = False

        for entry in data.get("trials", []) or []:
            try:
                conf = _clamp(float(entry["confidence"]), 0.0, 1.0)
                correct = bool(entry["correct"])
                task_type = entry.get("task_type")
                chain_flag = entry.get("chain_flag")
            except (KeyError, TypeError, ValueError):
                continue
            probe._trials.append(
                _Trial(
                    confidence=conf,
                    correct=correct,
                    task_type=task_type,
                    chain_flag=chain_flag,
                )
            )
            if not restored_calibrator:
                probe._calibrator.record(conf, correct)

        for entry in data.get("boundary", []) or []:
            try:
                known, ok = entry
            except (TypeError, ValueError):
                continue
            probe._boundary.append((bool(known), bool(ok)))

        return probe
