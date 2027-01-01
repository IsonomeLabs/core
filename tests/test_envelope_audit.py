"""Envelope audit + CLIPPED event + observable configured_damping (DEP-019).

Read-only phase-1 observability from research/safety-constrained-autonomy.md:

1. the tension event log records ``CLIPPED`` when ``axis.clip`` changes a
   step's target (both feedback paths), with ``delta`` = the signed amount
   the clamp removed;
2. ``TensionAxis.configured_damping`` carries the damping the axis was
   configured with, so an overwritten static ``damping`` field is detectable;
3. ``EnvelopeAudit`` reports per tick what bounded an axis — boundary
   occupancy, prospective clip binds, the stress deadband, the damping range,
   static-damping drift and damping pinned at the controller ceiling;
4. none of it touches the control path: positions, history, controller and
   the rest of the event log are identical with or without an audit attached.
"""

import json
import math

import pytest

from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.equilibrium import (
    DEFAULT_DEADBAND,
    EnvelopeAudit,
    EnvelopeSample,
    EquilibriumEngine,
    Feedback,
    TensionEventType,
)
from isonome.equilibrium.event_log import TensionEventLog
from isonome.mneme.pillar import MnemePillar
from isonome.praxis.pillar import PraxisPillar
from isonome.types import Pillar, TensionAxis

AXIS = "explore_exploit"
DEFAULT_BASE = {a.id: a.damping for a in EquilibriumEngine.DEFAULT_AXES}


def _fb(axis_id=AXIS, signal=0.0, confidence=1.0):
    return Feedback(
        source=Pillar.COGNITION,
        tension_axis_id=axis_id,
        signal=signal,
        confidence=confidence,
        reason="envelope audit test",
    )


def _engine(**kwargs):
    kwargs.setdefault("enable_event_log", True)
    kwargs.setdefault("event_log_max_events", 50_000)
    return EquilibriumEngine(**kwargs)


def _clipped(engine):
    log = engine.event_log
    assert log is not None
    return log.query(event_type=TensionEventType.CLIPPED)


class TestConfiguredDamping:
    def test_engine_stamps_configured_damping_from_the_axis(self):
        engine = EquilibriumEngine()
        for axis in engine.axes:
            assert axis.configured_damping == pytest.approx(axis.damping)
            assert axis.configured_damping == pytest.approx(DEFAULT_BASE[axis.id])

    def test_explicit_configured_damping_is_kept(self):
        axis = TensionAxis(
            id="custom",
            pillar=Pillar.COGNITION,
            pole_left="a",
            pole_right="b",
            damping=0.9,
            configured_damping=0.4,
        )
        engine = EquilibriumEngine(axes=[axis])
        stored = engine.get_axis("custom")
        assert stored.damping == pytest.approx(0.9)
        assert stored.configured_damping == pytest.approx(0.4)

    def test_default_is_none_on_a_bare_axis(self):
        axis = EquilibriumEngine.DEFAULT_AXES[0]
        assert axis.configured_damping is None

    def test_step_preserves_both_fields_under_adaptive_damping(self):
        engine = _engine(enable_adaptive_damping=True)
        before = engine.get_axis(AXIS)
        for _ in range(5):
            engine.apply_feedback(_fb(signal=0.5))
        after = engine.get_axis(AXIS)
        assert after.damping == pytest.approx(before.damping)
        assert after.configured_damping == pytest.approx(before.configured_damping)

    def test_to_dict_carries_configured_damping(self):
        payload = EquilibriumEngine().to_dict()
        row = next(r for r in payload["axes"] if r["id"] == AXIS)
        assert row["configured_damping"] == pytest.approx(DEFAULT_BASE[AXIS])

    def test_round_trip_preserves_both_dampings(self):
        engine = EquilibriumEngine()
        payload = engine.to_dict()
        restored = EquilibriumEngine.from_dict(payload)
        for axis in restored.axes:
            assert axis.configured_damping == pytest.approx(DEFAULT_BASE[axis.id])
            assert axis.damping == pytest.approx(DEFAULT_BASE[axis.id])

    def test_legacy_payload_adopts_stored_damping_as_base(self):
        payload = EquilibriumEngine().to_dict()
        for row in payload["axes"]:
            row.pop("configured_damping", None)
        restored = EquilibriumEngine.from_dict(payload)
        for axis in restored.axes:
            assert axis.configured_damping == pytest.approx(axis.damping)
        audit = restored.attach_envelope_audit()
        sample = audit.sample(restored)
        assert sample.static_damping_changed is False

    def test_polluted_payload_is_detectable(self):
        payload = EquilibriumEngine().to_dict()
        for row in payload["axes"]:
            row["damping"] = 0.95  # what the DEP-018 latch left behind
        restored = EquilibriumEngine.from_dict(payload)
        audit = restored.attach_envelope_audit()
        sample = audit.sample(restored)
        assert sample.static_damping_changed is True
        assert set(sample.latched_axes) == set(DEFAULT_BASE)
        for axis in restored.axes:
            assert axis.configured_damping == pytest.approx(DEFAULT_BASE[axis.id])

    def test_axis_repr_still_shows_the_static_field(self):
        axis = EquilibriumEngine().get_axis(AXIS)
        assert "damping=" in repr(axis)


class TestClippedEventSinglePath:
    def test_no_clip_records_only_feedback_applied(self):
        engine = _engine()
        engine.apply_feedback(_fb(signal=0.2))
        assert _clipped(engine) == []
        log = engine.event_log
        counts = log.count_by_type()
        assert counts[TensionEventType.CLIPPED] == 0
        assert counts[TensionEventType.FEEDBACK_APPLIED] == 1

    def test_upper_clip_records_one_clipped_event(self):
        engine = _engine()
        axis = engine.get_axis(AXIS)
        # Push the axis close to the wall, then one step past it.
        engine._axes[AXIS] = axis.model_copy(update={"position": 0.95})
        before = engine.get_axis(AXIS)
        engine.apply_feedback(_fb(signal=1.0))
        events = _clipped(engine)
        assert len(events) == 1
        ev = events[0]
        assert ev.axis_id == AXIS
        assert ev.position_after == pytest.approx(1.0)
        assert ev.position_before == pytest.approx(0.95)
        # delta is the signed amount removed: the clamp pulled the target down
        assert ev.delta < 0.0
        assert ev.delta == pytest.approx(ev.position_after - (
            before.position + 1.0 * (1.0 - before.damping)
        ))
        assert ev.confidence == pytest.approx(1.0)
        assert ev.tick > 0

    def test_lower_clip_records_positive_removed(self):
        engine = _engine()
        axis = engine.get_axis(AXIS)
        engine._axes[AXIS] = axis.model_copy(update={"position": -0.95})
        engine.apply_feedback(_fb(signal=-1.0))
        events = _clipped(engine)
        assert len(events) == 1
        assert events[0].position_after == pytest.approx(-1.0)
        assert events[0].delta > 0.0

    def test_custom_clip_bounds_are_respected(self):
        axis = TensionAxis(
            id="custom",
            pillar=Pillar.COGNITION,
            pole_left="a",
            pole_right="b",
            damping=0.5,
            clip=(-0.5, 0.5),
        )
        engine = _engine(axes=[axis])
        for _ in range(10):
            engine.apply_feedback(_fb("custom", signal=0.8))
        assert engine.get_axis("custom").position == pytest.approx(0.5)
        events = _clipped(engine)
        assert events, "the custom bound must bind"
        assert all(e.position_after == pytest.approx(0.5) for e in events)
        assert all(e.axis_id == "custom" for e in events)

    def test_clipped_and_feedback_applied_share_the_step_semantics(self):
        engine = _engine()
        engine._axes[AXIS] = engine.get_axis(AXIS).model_copy(update={"position": 0.9})
        engine.apply_feedback(_fb(signal=1.0))
        log = engine.event_log
        events = log.events()
        types = [e.event_type for e in events]
        assert types == [TensionEventType.CLIPPED, TensionEventType.FEEDBACK_APPLIED]
        assert events[0].tick < events[1].tick

    def test_clip_event_round_trips_through_log_serialization(self):
        engine = _engine()
        engine._axes[AXIS] = engine.get_axis(AXIS).model_copy(update={"position": 0.95})
        engine.apply_feedback(_fb(signal=1.0))
        log = engine.event_log
        restored = TensionEventLog.from_dict(json.loads(json.dumps(log.to_dict())))
        assert restored.count_by_type()[TensionEventType.CLIPPED] == 1
        assert restored.events()[0].event_type == TensionEventType.CLIPPED

    def test_no_event_log_still_steps_and_audits(self):
        engine = EquilibriumEngine()
        audit = engine.attach_envelope_audit()
        engine._axes[AXIS] = engine.get_axis(AXIS).model_copy(update={"position": 0.95})
        engine.apply_feedback(_fb(signal=1.0))
        sample = audit.sample(engine)
        assert sample.prospective_clip_binds == 1
        assert AXIS in sample.boundary_axes


class TestClippedEventBatchPath:
    def test_batch_records_one_clipped_event_per_bound_feedback(self):
        engine = _engine()
        for axis_id in ("explore_exploit", "shallow_deep"):
            engine._axes[axis_id] = engine._axes[axis_id].model_copy(
                update={"position": 0.95}
            )
        fbs = [_fb(axis_id, signal=1.0) for axis_id in sorted(DEFAULT_BASE)]
        engine.apply_feedback_batch(fbs)
        events = _clipped(engine)
        assert {e.axis_id for e in events} == {"explore_exploit", "shallow_deep"}
        assert len(events) == 2

    def test_batch_without_clipping_records_none(self):
        engine = _engine()
        engine.apply_feedback_batch(
            [_fb(axis_id, signal=0.1) for axis_id in sorted(DEFAULT_BASE)]
        )
        assert _clipped(engine) == []
        assert (
            engine.event_log.count_by_type()[TensionEventType.FEEDBACK_APPLIED]
            == len(DEFAULT_BASE)
        )

    def test_batch_clipped_delta_matches_reconstruction(self):
        engine = _engine()
        engine._axes[AXIS] = engine._axes[AXIS].model_copy(update={"position": 0.9})
        engine.apply_feedback_batch([_fb(AXIS, signal=1.0)])
        ev = _clipped(engine)[0]
        axis_before = DEFAULT_BASE[AXIS]
        candidate = 0.9 + 1.0 * (1.0 - axis_before)
        assert ev.position_after == pytest.approx(1.0)
        assert ev.delta == pytest.approx(1.0 - candidate)

    def test_batch_and_single_agree_on_bind_counts(self):
        single = _engine()
        batch = _engine()
        for engine in (single, batch):
            engine._axes[AXIS] = engine._axes[AXIS].model_copy(
                update={"position": 0.9}
            )
        single.apply_feedback(_fb(AXIS, signal=0.9))
        batch.apply_feedback_batch([_fb(AXIS, signal=0.9)])
        assert len(_clipped(single)) == len(_clipped(batch)) >= 1


class TestClipStats:
    def test_empty_log_clip_stats(self):
        stats = TensionEventLog().clip_stats()
        assert stats["total_clipped_events"] == 0
        assert stats["per_axis"] == {}
        assert stats["max_removed"] == 0.0

    def test_clip_stats_counts_and_magnitudes(self):
        engine = _engine()
        engine._axes[AXIS] = engine.get_axis(AXIS).model_copy(update={"position": 0.95})
        engine.apply_feedback(_fb(AXIS, signal=1.0))
        engine.apply_feedback(_fb(AXIS, signal=1.0))
        stats = engine.event_log.clip_stats()
        assert stats["total_clipped_events"] >= 1
        assert stats["per_axis"][AXIS] == stats["total_clipped_events"]
        assert stats["affected_axes"] == [AXIS]
        assert stats["affected_pillars"] == ["cognition"]
        assert stats["max_removed"] >= stats["mean_removed"] > 0.0


class TestEnvelopeSampleFields:
    def test_tick_numbering(self):
        engine = _engine()
        audit = engine.attach_envelope_audit()
        assert audit.sample(engine).tick == 1
        assert audit.sample(engine).tick == 2
        assert audit.sample(engine, tick=100).tick == 100
        assert audit.sample(engine).tick == 101

    def test_stress_matches_engine_tension_distance(self):
        engine = _engine()
        audit = engine.attach_envelope_audit()
        engine.apply_feedback(_fb(signal=0.6))
        sample = audit.sample(engine)
        assert sample.stress == pytest.approx(engine.tension_distance())
        assert sample.stress == pytest.approx(0.6 * (1 - DEFAULT_BASE[AXIS]) / math.sqrt(8))

    def test_stress_matches_pillar_view_stress_level(self):
        agent = IsonomeAgent(
            name="audit-agent",
            cognition=CognitionPillar(),
            praxis=PraxisPillar(),
            mneme=MnemePillar(),
        )
        audit = agent.engine.attach_envelope_audit()
        agent.engine.apply_feedback(_fb(signal=0.7))
        agent.tick()
        sample = audit.sample(agent.engine)
        view = agent._cognition.equilibrium_view
        assert view is not None
        assert sample.stress == pytest.approx(view.stress_level)
        assert sample.deadband_open == (view.stress_level > DEFAULT_DEADBAND)

    def test_deadband_validation(self):
        with pytest.raises(ValueError):
            EnvelopeAudit(deadband=-0.1)
        with pytest.raises(ValueError):
            EnvelopeAudit(deadband=float("nan"))

    def test_deadband_open_threshold(self):
        engine = _engine()
        audit = EnvelopeAudit(deadband=0.0)
        engine.attach_envelope_audit(audit)
        engine.apply_feedback(_fb(signal=0.5))
        assert audit.sample(engine).deadband_open is True
        idle = EnvelopeAudit(deadband=0.0)
        engine2 = _engine()
        engine2.attach_envelope_audit(idle)
        assert idle.sample(engine2).deadband_open is False

    def test_boundary_axes_after_driving_to_the_wall(self):
        engine = _engine()
        audit = engine.attach_envelope_audit()
        engine._axes[AXIS] = engine.get_axis(AXIS).model_copy(update={"position": 1.0})
        sample = audit.sample(engine)
        assert sample.boundary_axes == (AXIS,)
        assert audit.saturated_axes() == {AXIS: 1}
        assert audit.boundary_occupancy() == 1.0
        # one step in and the axis is no longer on the bound
        engine._axes[AXIS] = engine.get_axis(AXIS).model_copy(update={"position": 0.5})
        assert audit.sample(engine).boundary_axes == ()

    def test_boundary_occupancy_is_fraction_of_samples(self):
        samples = [
            EnvelopeSample(1, (AXIS,), 0, 1, 0.0, False, 0.3, 0.3, False, (), ()),
            EnvelopeSample(2, (), 0, 1, 0.0, False, 0.3, 0.3, False, (), ()),
            EnvelopeSample(3, ("shallow_deep",), 0, 1, 0.0, False, 0.3, 0.3, False, (), ()),
            EnvelopeSample(4, (), 1, 2, 0.0, False, 0.3, 0.3, False, (), ()),
        ]
        audit = EnvelopeAudit(samples=list(samples))
        assert audit.boundary_occupancy() == pytest.approx(0.5)
        assert audit.clip_bind_rate() == pytest.approx(1 / 5)
        assert audit.saturated_axes() == {AXIS: 1, "shallow_deep": 1}
        assert audit.bounded_by() == "CLAMP"

    def test_bounded_by_dynamics_when_nothing_bound(self):
        samples = [
            EnvelopeSample(1, (), 0, 8, 0.1, False, 0.3, 0.6, False, (), ()),
            EnvelopeSample(2, (), 0, 8, 0.1, False, 0.3, 0.6, False, (), ()),
        ]
        audit = EnvelopeAudit(samples=list(samples))
        assert audit.clip_bind_rate() == 0.0
        assert audit.boundary_occupancy() == 0.0
        assert audit.bounded_by() == "DYNAMICS"

    def test_bounded_by_clamp_on_binds_only(self):
        samples = [EnvelopeSample(1, (), 2, 8, 0.1, False, 0.3, 0.6, False, (), ())]
        assert EnvelopeAudit(samples=list(samples)).bounded_by() == "CLAMP"

    def test_empty_audit_aggregates(self):
        audit = EnvelopeAudit()
        assert audit.boundary_occupancy() == 0.0
        assert audit.clip_bind_rate() == 0.0
        assert audit.bounded_by() == "DYNAMICS"
        assert audit.saturated_axes() == {}
        assert audit.deadband_open_rate() == 0.0
        assert len(audit) == 0

    def test_counters_reset_after_each_sample(self):
        engine = _engine()
        audit = engine.attach_envelope_audit()
        engine._axes[AXIS] = engine.get_axis(AXIS).model_copy(update={"position": 0.95})
        engine.apply_feedback(_fb(signal=1.0))
        first = audit.sample(engine)
        second = audit.sample(engine)
        assert first.prospective_clip_binds == 1
        assert second.prospective_clip_binds == 0
        assert second.steps == 0
        assert second.clip_rate == 0.0

    def test_clip_rate_property(self):
        sample = EnvelopeSample(1, (), 3, 12, 0.0, False, 0.3, 0.3, False, (), ())
        assert sample.clip_rate == pytest.approx(0.25)
        assert EnvelopeSample(1, (), 0, 0, 0.0, False, 0.3, 0.3, False, (), ()).clip_rate == 0.0


class TestDampingFields:
    def test_static_damping_range_without_controller(self):
        engine = _engine()
        audit = engine.attach_envelope_audit()
        sample = audit.sample(engine)
        assert sample.damping_min == pytest.approx(min(DEFAULT_BASE.values()))
        assert sample.damping_max == pytest.approx(max(DEFAULT_BASE.values()))

    def test_effective_damping_range_with_controller(self):
        engine = _engine(enable_adaptive_damping=True)
        audit = engine.attach_envelope_audit()
        controller = engine.adaptive_damping
        controller._effective_damping[AXIS] = 0.95
        controller._effective_damping["shallow_deep"] = 0.1
        sample = audit.sample(engine)
        assert sample.damping_max == pytest.approx(0.95)
        assert sample.damping_min == pytest.approx(0.1)

    def test_pinned_axes_flags_ceiling_with_quiet_window(self):
        engine = _engine(enable_adaptive_damping=True)
        audit = engine.attach_envelope_audit()
        controller = engine.adaptive_damping
        # Quiet history (>= 4 samples, stddev ~0) + effective at the ceiling.
        for _ in range(5):
            engine._history[AXIS].append(0.5)
        sample = audit.sample(engine)
        assert AXIS not in sample.pinned_axes  # effective is still at base
        controller._effective_damping[AXIS] = controller.damping_max
        sample = audit.sample(engine)
        assert AXIS in sample.pinned_axes
        assert audit.pinned_axes()[AXIS] == 1

    def test_pinned_axes_ignores_an_oscillating_window(self):
        engine = _engine(enable_adaptive_damping=True)
        audit = engine.attach_envelope_audit()
        controller = engine.adaptive_damping
        for value in (0.9, -0.9, 0.9, -0.9, 0.9):
            engine._history[AXIS].append(value)
        controller._effective_damping[AXIS] = controller.damping_max
        assert AXIS not in audit.sample(engine).pinned_axes

    def test_pinned_axes_needs_enough_history(self):
        engine = _engine(enable_adaptive_damping=True)
        audit = engine.attach_envelope_audit()
        engine.adaptive_damping._effective_damping[AXIS] = 0.95
        engine._history[AXIS].append(0.1)  # < 4 samples
        assert audit.sample(engine).pinned_axes == ()

    def test_pinned_axes_empty_without_controller(self):
        engine = _engine()
        audit = engine.attach_envelope_audit()
        for _ in range(5):
            engine._history[AXIS].append(0.1)
        assert audit.sample(engine).pinned_axes == ()

    def test_static_damping_drift_is_reported_per_axis(self):
        engine = _engine()
        audit = engine.attach_envelope_audit()
        polluted = engine.get_axis(AXIS).model_copy(update={"damping": 0.9})
        engine._axes[AXIS] = polluted
        sample = audit.sample(engine)
        assert sample.static_damping_changed is True
        assert sample.latched_axes == (AXIS,)
        assert audit.latched_axes() == {AXIS: 1}


class TestAuditWiring:
    def test_attach_and_detach(self):
        engine = EquilibriumEngine()
        assert engine.envelope_audit is None
        audit = engine.attach_envelope_audit()
        assert engine.envelope_audit is audit
        assert engine.detach_envelope_audit() is audit
        assert engine.envelope_audit is None
        assert engine.detach_envelope_audit() is None

    def test_attach_existing_audit(self):
        audit = EnvelopeAudit(deadband=0.5)
        engine = EquilibriumEngine()
        assert engine.attach_envelope_audit(audit) is audit
        assert engine.envelope_audit.deadband == 0.5

    def test_from_engine_runs_driver_and_samples(self):
        engine = _engine()
        calls = {"n": 0}

        def driver(eng):
            calls["n"] += 1
            eng.apply_feedback(_fb(signal=0.2))

        audit = EnvelopeAudit.from_engine(engine, 6, driver=driver)
        assert calls["n"] == 6
        assert len(audit) == 6
        assert sum(s.steps for s in audit.samples) == 6
        assert engine.envelope_audit is audit

    def test_from_engine_without_driver(self):
        audit = EnvelopeAudit.from_engine(_engine(), 3)
        assert len(audit) == 3
        assert all(s.steps == 0 for s in audit.samples)

    def test_summary_and_to_dict_are_json_safe(self):
        engine = _engine()
        audit = engine.attach_envelope_audit()
        engine._axes[AXIS] = engine.get_axis(AXIS).model_copy(update={"position": 0.95})
        engine.apply_feedback(_fb(signal=1.0))
        audit.sample(engine)
        payload = audit.to_dict()
        text = json.dumps(payload)
        assert json.loads(text)["boundary_occupancy"] > 0.0
        assert payload["bounded_by"] == "CLAMP"
        for key in (
            "ticks",
            "steps",
            "prospective_clip_binds",
            "clip_bind_rate",
            "boundary_occupancy",
            "saturated_axes",
            "deadband_open_rate",
            "max_stress",
            "damping_min",
            "damping_max",
            "static_damping_changed",
            "latched_axes",
            "pinned_axes",
            "bounded_by",
            "samples",
        ):
            assert key in payload

    def test_audit_bind_count_matches_the_log(self):
        engine = _engine()
        audit = engine.attach_envelope_audit()
        engine._axes[AXIS] = engine.get_axis(AXIS).model_copy(update={"position": 0.9})
        engine.apply_feedback_batch(
            [_fb(axis_id, signal=1.0) for axis_id in sorted(DEFAULT_BASE)]
        )
        audit.sample(engine)
        assert sum(s.prospective_clip_binds for s in audit.samples) == len(_clipped(engine))


class TestReadOnlyGuarantee:
    def _trajectory(self, *, with_audit: bool) -> tuple[list[tuple[float, ...]], list[tuple], list[str]]:
        engine = _engine(enable_adaptive_damping=True, enable_velocity_tracking=True)
        audit = engine.attach_envelope_audit() if with_audit else None
        ids = sorted(DEFAULT_BASE)
        for t in range(40):
            sign = 1.0 if (t // 5) % 2 == 0 else -1.0
            engine.apply_feedback_batch(
                [_fb(axis_id, signal=sign * 0.8) for axis_id in ids]
            )
            if audit is not None:
                audit.sample(engine)
        positions = [tuple(e._axes[i].position for i in ids) for e in [engine]]
        damping = [
            (e._axes[i].damping, e._axes[i].configured_damping) for e in [engine] for i in ids
        ]
        log = engine.event_log
        return positions, damping, [x.event_type.name for x in log.events()]

    def test_positions_and_damping_are_identical_with_and_without_audit(self):
        with_audit = self._trajectory(with_audit=True)
        bare = self._trajectory(with_audit=False)
        assert with_audit == bare

    def test_audit_does_not_change_positions_step_by_step(self):
        a = _engine()
        b = _engine()
        a.attach_envelope_audit()
        ids = sorted(DEFAULT_BASE)
        for t in range(20):
            fbs = [_fb(axis_id, signal=0.3 if t % 2 else -0.3) for axis_id in ids]
            a.apply_feedback_batch(fbs)
            b.apply_feedback_batch(fbs)
            assert [x.position for x in a.axes] == [x.position for x in b.axes]
            assert a.tension_distance() == pytest.approx(b.tension_distance())
