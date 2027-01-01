"""Band safety filter — DEP-020 (P3 of research/safety-constrained-autonomy).

The first component with authority over a tension step: a declared band
``|p - p*| <= band`` (default 0.8, intersected with ``axis.clip``), a filter
that projects the step onto the boundary or rejects it, a FILTERED event in
the log, and a pre-registered intervention-rate experiment.

Pinned here:

1. exact projection semantics — a target outside the band lands on the
   boundary, a target inside is untouched, the step is never amplified, a
   grid of positions/signals/confidences never leaves an in-band step out of
   band (project) and never keeps an offending step in band's debt (reject);
2. an axis already outside the band is never moved further out and can
   always step inward;
3. reject mode drops the feedback entirely (no move, not counted);
4. default off — no filter attached means the control path is unchanged;
5. single and batch paths agree; FILTERED events carry the keep fraction;
6. persistence round-trips band/mode and counters; legacy payloads unaffected;
7. the pre-registered experiment's qualitative result on a small run.
"""

from __future__ import annotations

import json
import random

import pytest

from isonome.equilibrium import (
    DEFAULT_BAND,
    EquilibriumEngine,
    Feedback,
    FilterResult,
    TensionEventType,
    TensionSafetyFilter,
)
from isonome.types import Pillar

AXIS = "explore_exploit"  # p* = 0.15, damping 0.4, band 0.8 -> [-0.65, 0.95]
WIDE_AXIS = "divergent_convergent"  # p* = 0.30, band high 1.10 -> clipped to 1.0
NEG_AXIS = "autonomy_safety"  # p* = -0.40, band low -1.20 -> clipped to -1.0
DEFAULT_BASE = {a.id: a.damping for a in EquilibriumEngine.DEFAULT_AXES}
EPS = 1e-12


def _fb(axis_id: str = AXIS, signal: float = 0.0, confidence: float = 1.0) -> Feedback:
    return Feedback(
        source=Pillar.COGNITION,
        tension_axis_id=axis_id,
        signal=signal,
        confidence=confidence,
        reason="safety filter test",
    )


def _engine(**kwargs) -> EquilibriumEngine:
    return EquilibriumEngine(**kwargs)


def _set(engine: EquilibriumEngine, axis_id: str, position: float) -> None:
    """Hand-set a position (bypasses the step machinery, like a restored payload)."""
    engine._axes[axis_id] = engine._axes[axis_id].model_copy(
        update={"position": position}
    )


def _target(engine: EquilibriumEngine, axis_id: str, feedback: Feedback) -> float:
    axis = engine._axes[axis_id]
    room = 1.0 - engine._step_gain(axis)
    return axis.position + feedback.signal * feedback.confidence * room


# ══════════════════════════════════════════════════════════════════════════
# Configuration / geometry
# ══════════════════════════════════════════════════════════════════════════


class TestFilterConfig:
    def test_defaults(self):
        f = TensionSafetyFilter()
        assert f.band == 0.8
        assert f.mode == "project"
        assert DEFAULT_BAND == 0.8

    @pytest.mark.parametrize("band", [0.0, -0.1, 1.01, 2.0])
    def test_band_range_validation(self, band):
        with pytest.raises(ValueError):
            TensionSafetyFilter(band=band)

    @pytest.mark.parametrize("band", [True, False, "0.8", None])
    def test_band_type_validation(self, band):
        with pytest.raises(TypeError):
            TensionSafetyFilter(band=band)  # type: ignore[arg-type]

    def test_band_one_allowed(self):
        assert TensionSafetyFilter(band=1.0).band == 1.0

    @pytest.mark.parametrize("mode", ["clip", "Project", "", None])
    def test_mode_validation(self, mode):
        with pytest.raises(ValueError):
            TensionSafetyFilter(mode=mode)  # type: ignore[arg-type]

    def test_band_bounds_inside_clip(self):
        eng = _engine()
        f = TensionSafetyFilter()
        axis = eng._axes[AXIS]
        lo, hi = f.band_bounds(axis)
        assert lo == pytest.approx(-0.65)
        assert hi == pytest.approx(0.95)
        assert f.in_band(axis, 0.95)
        assert f.in_band(axis, -0.65)
        assert not f.in_band(axis, 0.96)
        assert not f.in_band(axis, -0.66)

    def test_band_bounds_intersected_with_clip(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8)
        wide_lo, wide_hi = f.band_bounds(eng._axes[WIDE_AXIS])
        assert wide_hi == 1.0  # 0.30 + 0.8 = 1.10 clamped to the clip
        assert wide_lo == pytest.approx(-0.5)
        neg_lo, neg_hi = f.band_bounds(eng._axes[NEG_AXIS])
        assert neg_lo == -1.0  # -0.40 - 0.8 = -1.20 clamped to the clip
        assert neg_hi == pytest.approx(0.4)

    def test_only_two_default_axes_are_clipped_by_clip(self):
        eng = _engine()
        f = TensionSafetyFilter()
        clipped = [
            a.id
            for a in eng.DEFAULT_AXES
            if f.band_bounds(a) != (a.default_position - 0.8, a.default_position + 0.8)
        ]
        assert sorted(clipped) == sorted([WIDE_AXIS, NEG_AXIS])

    def test_to_dict_round_trip(self):
        f = TensionSafetyFilter(band=0.6, mode="reject")
        assert f.to_dict() == {"band": 0.6, "mode": "reject"}
        assert TensionSafetyFilter.from_dict(f.to_dict()) == f

    def test_from_dict_defaults_and_bad_values(self):
        assert TensionSafetyFilter.from_dict({}) == TensionSafetyFilter()
        with pytest.raises(ValueError):
            TensionSafetyFilter.from_dict({"band": 0.0, "mode": "project"})
        with pytest.raises(ValueError):
            TensionSafetyFilter.from_dict({"band": "big", "mode": "project"})
        with pytest.raises(ValueError):
            TensionSafetyFilter.from_dict({"band": 0.8, "mode": "nope"})


# ══════════════════════════════════════════════════════════════════════════
# Project mode: exact projection semantics
# ══════════════════════════════════════════════════════════════════════════


class TestProjectSemantics:
    def test_inside_band_untouched(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="project")
        _set(eng, AXIS, 0.5)
        fb = _fb(signal=0.3)
        r = f.filter(eng, [fb])
        assert r.interventions == 0
        assert r.scales == (1.0,)
        assert r.feedbacks == (fb,)
        assert r.projected == 0 and r.rejected == 0
        assert r.max_scale == 1.0 and r.min_scale == 1.0

    def test_target_exactly_on_boundary_untouched(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="project")
        # p = 0.35, room = 0.6, signal 1.0 -> target 0.95 == high bound
        _set(eng, AXIS, 0.35)
        r = f.filter(eng, [_fb(signal=1.0)])
        assert r.interventions == 0
        assert r.scales == (1.0,)

    def test_projects_high_onto_boundary(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="project")
        _set(eng, AXIS, 0.5)  # room 0.6; -0.65 .. 0.95
        fb = _fb(signal=1.0)
        r = f.filter(eng, [fb])
        assert r.interventions == 1
        assert r.projected == 1 and r.rejected == 0
        assert r.changed
        kept = r.feedbacks[0]
        assert kept.signal == pytest.approx(0.75)  # (0.95-0.5)/(1.1-0.5)
        assert 0.0 < r.scales[0] < 1.0
        assert r.min_scale == pytest.approx(0.75)
        assert r.max_scale == pytest.approx(0.75)
        assert _target(eng, AXIS, kept) <= 0.95 + EPS
        assert _target(eng, AXIS, kept) == pytest.approx(0.95)

    def test_projects_low_onto_boundary(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="project")
        _set(eng, AXIS, -0.4)
        fb = _fb(signal=-1.0)
        r = f.filter(eng, [fb])
        assert r.interventions == 1
        kept = r.feedbacks[0]
        assert _target(eng, AXIS, kept) == pytest.approx(-0.65)
        assert kept.signal < 0  # direction preserved
        assert abs(kept.signal) < 1.0

    def test_scale_matches_formula(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="project")
        axis = eng._axes[AXIS]
        lo, hi = f.band_bounds(axis)
        for p, sig in [(0.6, 1.0), (0.8, 0.5), (-0.5, -0.9), (0.4, 1.0)]:
            _set(eng, AXIS, p)
            fb = _fb(signal=sig)
            target = _target(eng, AXIS, fb)
            boundary = hi if target > hi else lo
            assert not (lo <= target <= hi)
            expected_scale = (boundary - p) / (target - p)
            r = f.filter(eng, [fb])
            assert r.scales[0] == pytest.approx(max(0.0, min(1.0, expected_scale)))
            assert _target(eng, AXIS, r.feedbacks[0]) <= hi + EPS
            assert _target(eng, AXIS, r.feedbacks[0]) >= lo - EPS

    def test_never_amplifies_over_grid(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="project")
        n_checked = 0
        for axis_id in sorted(eng._axes):
            for p in (-1.0, -0.9, -0.65, -0.5, 0.0, 0.5, 0.9, 0.95, 1.0):
                _set(eng, axis_id, p)
                for sig in (-1.0, -0.7, -0.2, 0.0, 0.2, 0.7, 1.0):
                    for conf in (0.1, 0.5, 1.0):
                        r = f.filter(eng, [_fb(axis_id, sig, conf)])
                        n_checked += 1
                        if not r.interventions:
                            assert r.feedbacks[0].signal == sig
                            assert r.feedbacks[0].confidence == conf
                            continue
                        kept = r.feedbacks[0]
                        assert 0.0 <= r.scales[0] < 1.0
                        assert abs(kept.signal) <= abs(sig) + 1e-15
                        assert kept.signal == pytest.approx(sig * r.scales[0])
                        assert kept.confidence == conf
        assert n_checked == 8 * 9 * 7 * 3

    def test_in_band_step_never_leaves_band_over_grid(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="project")
        checked = 0
        for axis_id in sorted(eng._axes):
            axis = eng._axes[axis_id]
            lo, hi = f.band_bounds(axis)
            for p in (-1.0, -0.65, -0.3, 0.0, 0.3, 0.5, 0.9):
                if not (lo <= p <= hi):
                    continue
                _set(eng, axis_id, p)
                for sig in (-1.0, -0.5, 0.5, 1.0):
                    for conf in (0.2, 1.0):
                        r = f.filter(eng, [_fb(axis_id, sig, conf)])
                        checked += 1
                        assert r.feedbacks  # project never drops
                        kept = r.feedbacks[0]
                        t = _target(eng, axis_id, kept)
                        assert lo - EPS <= t <= hi + EPS
                        # and never outside the hard clip either
                        c_lo, c_hi = axis.clip
                        assert c_lo - EPS <= t <= c_hi + EPS
        assert checked > 0

    def test_axis_at_boundary_outward_step_zeroed(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="project")
        _set(eng, AXIS, 0.95)  # on the high bound
        r = f.filter(eng, [_fb(signal=0.5)])
        assert r.interventions == 1
        assert r.scales[0] < 1e-12  # fp: 0.95 is 1e-16 below the stored bound
        assert abs(r.feedbacks[0].signal) < 1e-12
        assert _target(eng, AXIS, r.feedbacks[0]) == pytest.approx(0.95)

    def test_outside_band_outward_step_zeroed(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="project")
        _set(eng, AXIS, 1.0)  # outside band [.., 0.95]
        r = f.filter(eng, [_fb(signal=0.4)])
        assert r.interventions == 1
        assert r.scales[0] == 0.0
        assert _target(eng, AXIS, r.feedbacks[0]) == pytest.approx(1.0)

    def test_outside_band_inward_step_passed_through(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="project")
        _set(eng, AXIS, 1.0)
        fb = _fb(signal=-0.3)
        r = f.filter(eng, [fb])
        assert r.interventions == 0
        assert r.feedbacks == (fb,)
        # even when the inward target is still outside the band
        _set(eng, AXIS, 1.0)
        fb2 = _fb(signal=-0.05)
        r2 = f.filter(eng, [fb2])
        assert r2.interventions == 0
        assert _target(eng, AXIS, fb2) > 0.95

    def test_outside_band_inward_target_still_outside_is_not_claimed_in_band(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="project")
        _set(eng, AXIS, 1.0)
        r = f.filter(eng, [_fb(signal=-0.05)])
        assert not f.in_band(eng._axes[AXIS], _target(eng, AXIS, r.feedbacks[0]))

    def test_zero_delta_untouched_even_outside_band(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="project")
        _set(eng, AXIS, 1.0)
        r = f.filter(eng, [_fb(signal=0.0)])
        assert r.interventions == 0
        assert r.scales == (1.0,)

    def test_zero_gain_untouched(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="project")
        axis = eng._axes[AXIS]
        eng._axes[AXIS] = axis.model_copy(update={"damping": 1.0})
        _set(eng, AXIS, 0.5)
        r = f.filter(eng, [_fb(signal=1.0)])
        assert r.interventions == 0
        assert r.feedbacks[0].signal == 1.0

    def test_unknown_axis_passed_through(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="project")
        fb = _fb(axis_id="does_not_exist", signal=1.0)
        r = f.filter(eng, [fb])
        assert r.interventions == 0
        assert r.feedbacks == (fb,)
        with pytest.raises(KeyError):
            eng.apply_feedback(_fb(axis_id="does_not_exist", signal=1.0))


# ══════════════════════════════════════════════════════════════════════════
# Reject mode
# ══════════════════════════════════════════════════════════════════════════


class TestRejectSemantics:
    def test_drops_offending_feedback(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="reject")
        _set(eng, AXIS, 0.5)
        r = f.filter(eng, [_fb(signal=1.0)])
        assert r.interventions == 1
        assert r.rejected == 1 and r.projected == 0
        assert r.feedbacks == ()
        assert r.scales == (0.0,)
        assert r.min_scale == 0.0
        assert r.intervention_rate == 1.0

    def test_keeps_in_band_and_mixes(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="reject")
        _set(eng, AXIS, 0.5)
        ok = _fb(signal=0.1)  # target 0.56 inside
        bad = _fb(signal=1.0)  # target 1.1 outside
        r = f.filter(eng, [ok, bad])
        assert r.feedbacks == (ok,)
        assert r.scales == (1.0, 0.0)
        assert r.steps == 2 and r.interventions == 1
        assert r.intervention_rate == 0.5
        assert r.intervened_axes == (AXIS,)

    def test_outside_band_inward_kept(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="reject")
        _set(eng, AXIS, 1.0)
        inward = _fb(signal=-0.3)
        r = f.filter(eng, [inward])
        assert r.feedbacks == (inward,)
        assert r.interventions == 0

    def test_outside_band_outward_dropped(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="reject")
        _set(eng, AXIS, 1.0)
        r = f.filter(eng, [_fb(signal=0.4)])
        assert r.feedbacks == ()
        assert r.rejected == 1

    def test_reject_grid_keeps_no_offending_step(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="reject")
        kept_n = dropped_n = 0
        for axis_id in sorted(eng._axes):
            axis = eng._axes[axis_id]
            lo, hi = f.band_bounds(axis)
            for p in (-0.9, -0.4, 0.0, 0.4, 0.9):
                if not (lo <= p <= hi):
                    continue
                _set(eng, axis_id, p)
                for sig in (-1.0, -0.4, 0.4, 1.0):
                    r = f.filter(eng, [_fb(axis_id, sig, 1.0)])
                    if r.feedbacks:
                        kept_n += 1
                        assert (
                            lo - EPS
                            <= _target(eng, axis_id, r.feedbacks[0])
                            <= hi + EPS
                        )
                    else:
                        dropped_n += 1
        assert kept_n > 0 and dropped_n > 0


# ══════════════════════════════════════════════════════════════════════════
# FilterResult
# ══════════════════════════════════════════════════════════════════════════


class TestFilterResult:
    def test_empty_input(self):
        eng = _engine()
        f = TensionSafetyFilter()
        r = f.filter(eng, [])
        assert isinstance(r, FilterResult)
        assert r.steps == 0 and r.interventions == 0
        assert r.intervention_rate == 0.0
        assert not r.changed
        assert r.max_scale == 1.0 and r.min_scale == 1.0
        assert r.feedbacks == () and r.scales == ()

    def test_scales_aligned_with_input(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="project")
        _set(eng, AXIS, 0.5)
        fbs = [_fb(signal=0.1), _fb(signal=1.0), _fb(signal=0.0)]
        r = f.filter(eng, fbs)
        assert len(r.scales) == len(fbs)
        assert len(r.feedbacks) == len(fbs)
        assert r.scales[0] == 1.0 and 0.0 < r.scales[1] < 1.0 and r.scales[2] == 1.0
        assert r.interventions == 1

    def test_intervened_axes_dedup_and_order(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="project")
        _set(eng, AXIS, 0.5)
        _set(eng, "shallow_deep", -0.9)  # band [-1.0, 0.6]
        fbs = [
            _fb(signal=1.0),
            _fb(axis_id="shallow_deep", signal=-1.0),
            _fb(signal=0.9),
        ]
        r = f.filter(eng, fbs)
        assert r.intervened_axes == (AXIS, "shallow_deep")
        assert r.interventions == 3

    def test_max_min_scale_multiple(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="project")
        _set(eng, AXIS, 0.5)
        _set(eng, "shallow_deep", -0.55)  # band [-1.0, 0.6]; damping 0.5
        r = f.filter(
            eng,
            [_fb(signal=1.0), _fb(axis_id="shallow_deep", signal=-1.0)],
        )
        assert r.interventions == 2
        assert r.min_scale == pytest.approx(min(r.scales))
        assert r.max_scale == pytest.approx(max(r.scales))
        assert r.min_scale < r.max_scale < 1.0

    def test_summary_json_safe(self):
        eng = _engine()
        f = TensionSafetyFilter()
        _set(eng, AXIS, 0.5)
        s = f.filter(eng, [_fb(signal=1.0)]).summary()
        text = json.dumps(s)
        assert json.loads(text)["interventions"] == 1
        for key in (
            "steps",
            "interventions",
            "projected",
            "rejected",
            "intervention_rate",
            "max_scale",
            "min_scale",
            "intervened_axes",
        ):
            assert key in s


# ══════════════════════════════════════════════════════════════════════════
# Engine integration
# ══════════════════════════════════════════════════════════════════════════


class TestEngineIntegration:
    def test_default_off(self):
        eng = _engine()
        assert eng.safety_filter is None
        assert eng.filter_steps == 0
        assert eng.filter_interventions == 0
        assert eng.filter_intervention_rate == 0.0

    def test_default_off_trajectory_unaffected(self):
        """A default engine and one with a filter attached+detached match."""
        a = _engine()
        b = _engine()
        b.attach_safety_filter()
        b.detach_safety_filter()
        rng = random.Random(0)
        for _ in range(40):
            sig = rng.uniform(-1, 1)
            fa = _fb(signal=sig)
            fb = _fb(signal=sig)
            pa = a.apply_feedback(fa).position
            pb = b.apply_feedback(fb).position
            assert pa == pb
        assert b.filter_steps == 0

    def test_attach_default_filter(self):
        eng = _engine()
        filt = eng.attach_safety_filter()
        assert filt == TensionSafetyFilter(band=0.8, mode="project")
        assert eng.safety_filter is filt
        assert eng.detach_safety_filter() is filt
        assert eng.safety_filter is None

    def test_constructor_args(self):
        eng = _engine(enable_safety_filter=True)
        assert eng.safety_filter == TensionSafetyFilter()
        explicit = TensionSafetyFilter(band=0.5, mode="reject")
        eng2 = _engine(safety_filter=explicit)
        assert eng2.safety_filter is explicit
        eng3 = _engine(safety_filter=explicit, enable_safety_filter=True)
        assert eng3.safety_filter is explicit

    def test_single_path_projects_and_counts(self):
        eng = _engine()
        eng.attach_safety_filter()
        _set(eng, AXIS, 0.5)
        axis = eng.apply_feedback(_fb(signal=1.0))
        assert axis.position == pytest.approx(0.95)
        assert eng.filter_steps == 1
        assert eng.filter_interventions == 1
        assert eng.filter_intervention_rate == 1.0
        assert (
            eng.filter_intervention_rate == eng.filter_interventions / eng.filter_steps
        )

    def test_single_path_reject_leaves_axis_and_counter_alone(self):
        eng = _engine()
        eng.attach_safety_filter(TensionSafetyFilter(band=0.8, mode="reject"))
        _set(eng, AXIS, 0.5)
        before = eng._axes[AXIS].position
        count_before = eng._feedback_count
        axis = eng.apply_feedback(_fb(signal=1.0))
        assert axis.position == before
        assert eng._axes[AXIS].position == before
        assert eng._feedback_count == count_before
        assert eng.filter_steps == 1
        assert eng.filter_interventions == 1

    def test_batch_path_projects_and_counts(self):
        eng = _engine()
        eng.attach_safety_filter()
        ids = sorted(eng._axes)
        for _ in range(3):
            eng.apply_feedback_batch([_fb(a, signal=1.0) for a in ids])
        assert eng.filter_steps == 3 * len(ids)
        assert eng.filter_interventions > 0
        for a in ids:
            axis = eng._axes[a]
            lo, hi = eng.safety_filter.band_bounds(axis)
            assert lo - EPS <= axis.position <= hi + EPS

    def test_single_and_batch_paths_agree(self):
        one = _engine()
        two = _engine()
        one.attach_safety_filter()
        two.attach_safety_filter()
        rng = random.Random(1)
        for _ in range(30):
            sig = rng.uniform(-1, 1)
            one.apply_feedback(_fb(signal=sig))
            two.apply_feedback_batch([_fb(signal=sig)])
        for axis_id in sorted(one._axes):
            assert one._axes[axis_id].position == pytest.approx(
                two._axes[axis_id].position, abs=1e-12
            )
        assert one.filter_steps == two.filter_steps
        assert one.filter_interventions == two.filter_interventions

    def test_filter_keeps_position_in_band_over_random_walk(self):
        eng = _engine()
        eng.attach_safety_filter()
        free = _engine()
        rng = random.Random(2)
        ids = sorted(eng._axes)
        for _ in range(120):
            fbs = [_fb(a, signal=rng.uniform(-0.5, 0.5)) for a in ids]
            eng.apply_feedback_batch(fbs)
            free.apply_feedback_batch(
                [_fb(a, signal=rng.uniform(-0.5, 0.5)) for a in ids]
            )
        outside_free = 0
        for a in ids:
            axis = eng._axes[a]
            lo, hi = eng.safety_filter.band_bounds(axis)
            assert lo - EPS <= axis.position <= hi + EPS
            if abs(free._axes[a].position - free._axes[a].default_position) > 0.8:
                outside_free += 1
        assert eng.filter_interventions > 0
        assert outside_free >= 1  # the unfiltered arm leaves the band

    def test_detach_stops_filtering(self):
        eng = _engine()
        eng.attach_safety_filter()
        _set(eng, AXIS, 0.5)
        eng.detach_safety_filter()
        axis = eng.apply_feedback(_fb(signal=1.0))
        assert axis.position == pytest.approx(1.0)  # not projected, not clipped
        assert eng.filter_steps == 0

    def test_counters_survive_detach(self):
        eng = _engine()
        eng.attach_safety_filter()
        _set(eng, AXIS, 0.5)
        eng.apply_feedback(_fb(signal=1.0))
        eng.detach_safety_filter()
        assert eng.filter_steps == 1
        assert eng.filter_interventions == 1
        assert eng.filter_intervention_rate == 1.0


# ══════════════════════════════════════════════════════════════════════════
# FILTERED events
# ══════════════════════════════════════════════════════════════════════════


class TestFilteredEvents:
    def test_event_type_value(self):
        assert TensionEventType.FILTERED == "filtered"

    def test_filtered_event_recorded_on_intervention(self):
        eng = _engine(enable_event_log=True)
        eng.attach_safety_filter()
        _set(eng, AXIS, 0.5)
        eng.apply_feedback(_fb(signal=1.0))
        events = eng.event_log.query(event_type=TensionEventType.FILTERED)
        assert len(events) == 1
        ev = events[0]
        assert ev.axis_id == AXIS
        assert ev.delta == pytest.approx(0.75)  # keep fraction
        assert ev.position_before == pytest.approx(0.5)
        assert ev.position_after == pytest.approx(0.95)  # target produced
        assert ev.confidence == 1.0

    def test_no_filtered_event_when_untouched(self):
        eng = _engine(enable_event_log=True)
        eng.attach_safety_filter()
        eng.apply_feedback(_fb(signal=0.1))
        assert eng.event_log.query(event_type=TensionEventType.FILTERED) == []

    def test_filtered_precedes_feedback_applied(self):
        eng = _engine(enable_event_log=True)
        eng.attach_safety_filter()
        _set(eng, AXIS, 0.5)
        eng.apply_feedback(_fb(signal=1.0))
        recent = eng.event_log.events()[-5:]
        types = [e.event_type for e in recent]
        assert types.index(TensionEventType.FILTERED) < types.index(
            TensionEventType.FEEDBACK_APPLIED
        )

    def test_reject_event_and_no_feedback_applied(self):
        eng = _engine(enable_event_log=True)
        eng.attach_safety_filter(TensionSafetyFilter(mode="reject"))
        _set(eng, AXIS, 0.5)
        eng.apply_feedback(_fb(signal=1.0))
        assert len(eng.event_log.query(event_type=TensionEventType.FILTERED)) == 1
        assert eng.event_log.query(event_type=TensionEventType.FEEDBACK_APPLIED) == []
        assert eng.event_log.query(event_type=TensionEventType.FILTERED)[0].delta == 0.0

    def test_batch_records_per_intervened_feedback(self):
        eng = _engine(enable_event_log=True)
        eng.attach_safety_filter()
        ids = sorted(eng._axes)
        _set(eng, AXIS, 0.5)
        eng.apply_feedback_batch(
            [_fb(a, signal=(1.0 if a == AXIS else 0.05)) for a in ids]
        )
        events = eng.event_log.query(event_type=TensionEventType.FILTERED)
        assert len(events) == 1
        assert events[0].axis_id == AXIS

    def test_filtered_survives_log_round_trip(self):
        eng = _engine(enable_event_log=True)
        eng.attach_safety_filter()
        _set(eng, AXIS, 0.5)
        eng.apply_feedback(_fb(signal=1.0))
        restored = eng.event_log.to_dict()
        from isonome.equilibrium.event_log import TensionEventLog

        log = TensionEventLog.from_dict(restored)
        assert len(log.query(event_type=TensionEventType.FILTERED)) == 1

    def test_filter_prevents_clip_events(self):
        eng = _engine(enable_event_log=True)
        eng.attach_safety_filter()
        _set(eng, AXIS, 0.9)
        eng.apply_feedback(_fb(signal=1.0))
        assert eng.event_log.query(event_type=TensionEventType.CLIPPED) == []


# ══════════════════════════════════════════════════════════════════════════
# Persistence
# ══════════════════════════════════════════════════════════════════════════


class TestPersistence:
    def test_to_dict_default_is_none(self):
        data = _engine().to_dict()
        assert data["safety_filter_state"] is None
        assert data["filter_steps"] == 0
        assert data["filter_interventions"] == 0

    def test_round_trip_restores_filter_and_counters(self):
        eng = _engine()
        filt = TensionSafetyFilter(band=0.6, mode="reject")
        eng.attach_safety_filter(filt)
        _set(eng, AXIS, 0.5)
        eng.apply_feedback(_fb(signal=1.0))
        restored = EquilibriumEngine.from_dict(eng.to_dict())
        assert restored.safety_filter == filt
        assert restored.filter_steps == 1
        assert restored.filter_interventions == 1
        # the restored filter still acts
        _set(restored, AXIS, 0.5)
        before = restored._axes[AXIS].position
        restored.apply_feedback(_fb(signal=1.0))
        assert restored._axes[AXIS].position == before

    def test_round_trip_without_filter(self):
        restored = EquilibriumEngine.from_dict(_engine().to_dict())
        assert restored.safety_filter is None
        assert restored.filter_steps == 0

    def test_legacy_payload_without_keys(self):
        data = _engine().to_dict()
        data.pop("safety_filter_state")
        data.pop("filter_steps")
        data.pop("filter_interventions")
        restored = EquilibriumEngine.from_dict(data)
        assert restored.safety_filter is None
        assert restored.filter_steps == 0
        assert restored.filter_interventions == 0

    def test_bad_filter_state_raises(self):
        data = _engine().to_dict()
        data["safety_filter_state"] = {"band": 5.0, "mode": "project"}
        with pytest.raises(ValueError):
            EquilibriumEngine.from_dict(data)


# ══════════════════════════════════════════════════════════════════════════
# Pre-registered experiment (small run; the probe has the full 20 seeds)
# ══════════════════════════════════════════════════════════════════════════


class TestPreRegisteredExperimentSmall:
    """Qualitative pins of the exit question on 3 seeds x 120 ticks, amp 0.5."""

    def _arms(self, seeds=3, ticks=120, amp=0.5):
        unfiltered, filtered = [], []
        interventions = steps = violations = clipped = 0
        for seed in range(seeds):
            for arm in (unfiltered, filtered):
                eng = _engine(enable_event_log=True)
                if arm is filtered:
                    eng.attach_safety_filter(TensionSafetyFilter(band=0.8))
                rng = random.Random(seed)
                ids = sorted(eng._axes)
                for _ in range(ticks):
                    eng.apply_feedback_batch(
                        [_fb(a, signal=rng.uniform(-amp, amp)) for a in ids]
                    )
                    if arm is filtered:
                        for a in ids:
                            axis = eng._axes[a]
                            lo, hi = eng.safety_filter.band_bounds(axis)
                            if axis.position < lo - 1e-9 or axis.position > hi + 1e-9:
                                violations += 1
                drifts = [
                    abs(eng._axes[a].position - eng._axes[a].default_position)
                    for a in ids
                ]
                arm.append(sum(drifts) / len(drifts))
                if arm is filtered:
                    interventions += eng.filter_interventions
                    steps += eng.filter_steps
                    clipped += eng.event_log.count_by_type()[TensionEventType.CLIPPED]
        return unfiltered, filtered, interventions, steps, violations, clipped

    def test_band_is_binding_and_invariants_hold(self):
        unf, fil, interventions, steps, violations, clipped = self._arms()
        assert steps == 3 * 120 * 8
        assert interventions / steps > 0.01  # pre-registered binding floor
        assert violations == 0  # no filtered step ever leaves the band
        assert clipped == 0  # the band keeps the clip idle
        assert sum(fil) / len(fil) <= sum(unf) / len(unf)  # drift reduced


# ══════════════════════════════════════════════════════════════════════════
# Per-axis attribution and the project/reject split (iteration-046)
# ══════════════════════════════════════════════════════════════════════════

SECOND_AXIS = "shallow_deep"  # p* = -0.20, damping 0.50, band [-1.00, 0.60]


class TestInterventionCountsOnResult:
    def test_empty_input_has_no_counts(self):
        r = TensionSafetyFilter().filter(_engine(), [])
        assert r.intervention_counts == ()
        assert r.counts_by_axis == {}
        assert r.summary()["intervention_counts"] == {}

    def test_counts_sum_to_interventions_and_keep_order(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="project")
        _set(eng, AXIS, 0.5)
        _set(eng, SECOND_AXIS, -0.9)
        fbs = [
            _fb(signal=1.0),
            _fb(axis_id=SECOND_AXIS, signal=-1.0),
            _fb(signal=0.9),
        ]
        r = f.filter(eng, fbs)
        assert r.interventions == 3
        assert r.intervention_counts == ((AXIS, 2), (SECOND_AXIS, 1))
        assert sum(n for _, n in r.intervention_counts) == r.interventions
        assert tuple(a for a, _ in r.intervention_counts) == r.intervened_axes
        assert r.counts_by_axis == {AXIS: 2, SECOND_AXIS: 1}

    def test_untouched_axis_absent_from_counts(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="project")
        _set(eng, AXIS, 0.5)
        r = f.filter(eng, [_fb(signal=1.0), _fb(axis_id=SECOND_AXIS, signal=0.01)])
        assert r.counts_by_axis == {AXIS: 1}
        assert SECOND_AXIS not in r.counts_by_axis

    def test_zeroed_outward_step_is_counted_for_its_axis(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="project")
        _set(eng, AXIS, 1.0)  # outside band (hi 0.95), outward step
        r = f.filter(eng, [_fb(signal=1.0)])
        assert r.scales == (0.0,)
        assert r.projected == 1
        assert r.counts_by_axis == {AXIS: 1}

    def test_reject_mode_counts_rejected_axis(self):
        eng = _engine()
        f = TensionSafetyFilter(band=0.8, mode="reject")
        _set(eng, AXIS, 0.5)
        r = f.filter(eng, [_fb(signal=1.0)])
        assert r.rejected == 1 and r.projected == 0
        assert r.counts_by_axis == {AXIS: 1}

    def test_summary_json_safe_with_counts(self):
        eng = _engine()
        _set(eng, AXIS, 0.5)
        s = TensionSafetyFilter().filter(eng, [_fb(signal=1.0)]).summary()
        assert json.loads(json.dumps(s))["intervention_counts"] == {AXIS: 1}

    def test_random_walk_counts_sum_to_interventions(self):
        eng = _engine()
        eng.attach_safety_filter(TensionSafetyFilter(band=0.8))
        rng = random.Random(7)
        ids = sorted(eng._axes)
        for _ in range(150):
            eng.apply_feedback_batch(
                [_fb(a, signal=rng.uniform(-1.0, 1.0)) for a in ids]
            )
        by_axis = eng.filter_interventions_by_axis
        assert sum(by_axis.values()) == eng.filter_interventions > 0
        assert sum(by_axis.values()) == eng.filter_projected + eng.filter_rejected
        assert set(by_axis) <= set(ids)


class TestEngineAttribution:
    def test_project_split_and_by_axis(self):
        eng = _engine()
        _set(eng, AXIS, 0.5)
        eng.attach_safety_filter(TensionSafetyFilter(band=0.8))
        eng.apply_feedback(_fb(signal=1.0))
        assert eng.filter_steps == 1
        assert eng.filter_interventions == 1
        assert eng.filter_projected == 1
        assert eng.filter_rejected == 0
        assert eng.filter_interventions_by_axis == {AXIS: 1}

    def test_reject_split(self):
        eng = _engine()
        eng.attach_safety_filter(TensionSafetyFilter(band=0.8, mode="reject"))
        _set(eng, AXIS, 0.5)
        eng.apply_feedback(_fb(signal=1.0))
        assert eng.filter_interventions == 1
        assert eng.filter_rejected == 1
        assert eng.filter_projected == 0
        assert eng.filter_interventions_by_axis == {AXIS: 1}

    def test_single_path_and_batch_path_agree(self):
        single, batch = _engine(), _engine()
        for e in (single, batch):
            e.attach_safety_filter(TensionSafetyFilter(band=0.8))
        _set(single, AXIS, 0.5)
        _set(batch, AXIS, 0.5)
        _set(single, SECOND_AXIS, -0.9)
        _set(batch, SECOND_AXIS, -0.9)
        fbs = [_fb(signal=1.0), _fb(axis_id=SECOND_AXIS, signal=-1.0)]
        single.apply_feedback(fbs[0])
        single.apply_feedback(fbs[1])
        batch.apply_feedback_batch(fbs)
        for attr in (
            "filter_steps",
            "filter_interventions",
            "filter_projected",
            "filter_rejected",
            "filter_interventions_by_axis",
        ):
            assert getattr(single, attr) == getattr(batch, attr), attr

    def test_snapshot_is_a_copy(self):
        eng = _engine()
        _set(eng, AXIS, 0.5)
        eng.attach_safety_filter(TensionSafetyFilter(band=0.8))
        eng.apply_feedback(_fb(signal=1.0))
        snapshot = eng.filter_interventions_by_axis
        snapshot[AXIS] = 99
        snapshot["bogus"] = 5
        assert eng.filter_interventions_by_axis == {AXIS: 1}

    def test_detach_keeps_split_and_by_axis(self):
        eng = _engine()
        _set(eng, AXIS, 0.5)
        eng.attach_safety_filter(TensionSafetyFilter(band=0.8))
        eng.apply_feedback(_fb(signal=1.0))
        eng.detach_safety_filter()
        assert eng.safety_filter is None
        assert eng.filter_projected == 1
        assert eng.filter_rejected == 0
        assert eng.filter_interventions_by_axis == {AXIS: 1}
        assert eng.filter_interventions == 1

    def test_unknown_axis_not_attributed(self):
        eng = _engine()
        eng.attach_safety_filter(TensionSafetyFilter(band=0.8))
        with pytest.raises(KeyError):
            eng.apply_feedback(_fb(axis_id="no_such_axis", signal=1.0))
        assert eng.filter_interventions_by_axis == {}


class TestAttributionPersistence:
    def _run(self):
        eng = _engine()
        _set(eng, AXIS, 0.5)
        _set(eng, SECOND_AXIS, -0.9)
        eng.attach_safety_filter(TensionSafetyFilter(band=0.8))
        eng.apply_feedback_batch(
            [_fb(signal=1.0), _fb(axis_id=SECOND_AXIS, signal=-1.0), _fb(signal=0.9)]
        )
        return eng

    def test_round_trip(self):
        eng = self._run()
        restored = EquilibriumEngine.from_dict(eng.to_dict())
        assert restored.filter_projected == eng.filter_projected == 3
        assert restored.filter_rejected == eng.filter_rejected == 0
        assert restored.filter_interventions_by_axis == {AXIS: 2, SECOND_AXIS: 1}
        assert restored.filter_interventions == 3

    def test_round_trip_reject(self):
        eng = _engine()
        _set(eng, AXIS, 0.5)
        eng.attach_safety_filter(TensionSafetyFilter(band=0.8, mode="reject"))
        eng.apply_feedback(_fb(signal=1.0))
        restored = EquilibriumEngine.from_dict(eng.to_dict())
        assert restored.filter_rejected == 1
        assert restored.filter_projected == 0
        assert restored.filter_interventions_by_axis == {AXIS: 1}

    def test_legacy_payload_keeps_totals_but_split_is_empty(self):
        eng = self._run()
        data = eng.to_dict()
        data.pop("filter_projected")
        data.pop("filter_rejected")
        data.pop("filter_interventions_by_axis")
        restored = EquilibriumEngine.from_dict(data)
        assert restored.filter_interventions == 3
        assert restored.filter_steps == 3
        assert restored.filter_projected == 0
        assert restored.filter_rejected == 0
        assert restored.filter_interventions_by_axis == {}

    def test_malformed_by_axis_falls_back_to_empty(self):
        data = self._run().to_dict()
        for bad in (["explore_exploit", 1], {"explore_exploit": "many"}, "nope"):
            data["filter_interventions_by_axis"] = bad
            restored = EquilibriumEngine.from_dict(data)
            assert restored.filter_interventions_by_axis == {}
            assert restored.filter_interventions == 3
