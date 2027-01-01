"""Regression tests for the adaptive damping latch (DEP-018 / iteration-043).

``apply_feedback`` and ``apply_feedback_batch`` used to store the axis with the
controller's *effective* damping written into ``TensionAxis.damping``. That
field is the configured static value and the anchor the controller's decay
branch compares against, so after the first boost ``current - decay_rate >
base_damping`` was never true, damping could never fall, and the polluted
field was persisted by ``to_dict()``.

These tests pin the contract after the fix:

1. static damping survives a boost on both feedback paths
2. the step still runs at the effective damping (smaller movement)
3. quiet ticks decay the effective damping back to the configured base
   and stop there (the base remains a floor)
4. persistence keeps configured damping and the base anchor, and the
   restored engine still recovers
5. the health score's oscillation component can see a boosted axis
6. the batch path's event log still reconstructs ``position_before`` with
   the gain actually used (effective, not static)
"""

import itertools
import json

import pytest

from isonome.equilibrium import EquilibriumEngine, Feedback, TensionEventType
from isonome.types import Pillar, TensionAxis

BASE = {a.id: a.damping for a in EquilibriumEngine.DEFAULT_AXES}
AXIS_IDS = sorted(BASE)
QUIET_SIGNAL = 0.01


def _fb(axis_id, signal):
    return Feedback(
        source=Pillar.COGNITION,
        tension_axis_id=axis_id,
        signal=signal,
        confidence=1.0,
        reason="adaptive-damping-latch test",
    )


def _burst(e: EquilibriumEngine, ticks: int = 200, *, batch: bool = True) -> None:
    """Coherent +-1.0 sign-flip every 5 ticks — the DEP-018 oscillation episode."""
    for t in range(ticks):
        sign = 1.0 if (t // 5) % 2 == 0 else -1.0
        fbs = [_fb(a, sign) for a in AXIS_IDS]
        if batch:
            e.apply_feedback_batch(fbs)
        else:
            for fb in fbs:
                e.apply_feedback(fb)


def _quiet(e: EquilibriumEngine, ticks: int) -> None:
    for _ in range(ticks):
        e.apply_feedback_batch([_fb(a, QUIET_SIGNAL) for a in AXIS_IDS])


class TestStaticDampingPreserved:
    def test_batch_burst_preserves_configured_damping(self):
        e = EquilibriumEngine(enable_adaptive_damping=True)
        _burst(e)
        for axis_id in AXIS_IDS:
            assert e.get_axis(axis_id).damping == pytest.approx(BASE[axis_id])
            assert e._axes[axis_id].damping == pytest.approx(BASE[axis_id])
        # ...while the controller did boost at least one axis above its base
        boosted = [
            a
            for a in AXIS_IDS
            if e.adaptive_damping.effective_damping(a) > BASE[a] + 1e-9
        ]
        assert boosted, "burst should have boosted effective damping"

    def test_single_feedback_burst_preserves_configured_damping(self):
        e = EquilibriumEngine(enable_adaptive_damping=True)
        _burst(e, batch=False)
        for axis_id in AXIS_IDS:
            assert e.get_axis(axis_id).damping == pytest.approx(BASE[axis_id])
        boosted = [
            a
            for a in AXIS_IDS
            if e.adaptive_damping.effective_damping(a) > BASE[a] + 1e-9
        ]
        assert boosted

    def test_step_uses_effective_damping_not_static(self):
        """One step at eff=0.9 moves by (1-0.9)*signal, not (1-base)*signal."""
        axis = TensionAxis(
            id="explore_exploit",
            pillar=Pillar.COGNITION,
            pole_left="explore",
            pole_right="exploit",
            default_position=0.15,
            damping=0.4,
        )
        e = EquilibriumEngine(axes=[axis], enable_adaptive_damping=True)
        e.adaptive_damping._effective_damping["explore_exploit"] = 0.9

        before = e.get_axis("explore_exploit").position
        out = e.apply_feedback(_fb("explore_exploit", 0.2))
        assert out.position - before == pytest.approx(0.2 * 0.1)
        # The stored axis still reports the configured value
        assert out.damping == pytest.approx(0.4)
        assert e.get_axis("explore_exploit").damping == pytest.approx(0.4)


class TestRecovery:
    def test_quiet_ticks_decay_effective_damping_to_base(self):
        e = EquilibriumEngine(enable_adaptive_damping=True)
        _burst(e)
        after_burst = {a: e.adaptive_damping.effective_damping(a) for a in AXIS_IDS}
        assert any(after_burst[a] > BASE[a] for a in AXIS_IDS)

        _quiet(e, 400)
        for axis_id in AXIS_IDS:
            assert e.adaptive_damping.effective_damping(axis_id) == pytest.approx(
                BASE[axis_id], abs=1e-9
            )
            assert e.get_axis(axis_id).damping == pytest.approx(BASE[axis_id])

    def test_effective_damping_never_decays_below_base(self):
        e = EquilibriumEngine(enable_adaptive_damping=True)
        _burst(e)
        _quiet(e, 600)
        for axis_id in AXIS_IDS:
            eff = e.adaptive_damping.effective_damping(axis_id)
            assert eff >= BASE[axis_id] - 1e-12
            assert eff == pytest.approx(BASE[axis_id], abs=1e-9)

    def test_boost_then_decay_visible_in_trajectory(self):
        """Effective damping falls over the quiet phase (monotone non-increasing)."""
        e = EquilibriumEngine(enable_adaptive_damping=True)
        _burst(e)
        seen = []
        for _ in range(200):
            e.apply_feedback_batch([_fb(a, QUIET_SIGNAL) for a in AXIS_IDS])
            seen.append(e.adaptive_damping.effective_damping("divergent_convergent"))
        assert seen[0] >= seen[-1]
        assert seen[-1] == pytest.approx(BASE["divergent_convergent"], abs=1e-9)
        assert all(b <= a + 1e-12 for a, b in itertools.pairwise(seen))


class TestPersistence:
    def test_round_trip_keeps_configured_damping_and_anchor(self):
        e = EquilibriumEngine(enable_adaptive_damping=True)
        _burst(e)
        eff_before = {a: e.adaptive_damping.effective_damping(a) for a in AXIS_IDS}
        payload = json.loads(json.dumps(e.to_dict()))
        e2 = EquilibriumEngine.from_dict(payload)

        for axis_id in AXIS_IDS:
            assert e2.get_axis(axis_id).damping == pytest.approx(BASE[axis_id])
            assert e2.adaptive_damping.effective_damping(axis_id) == pytest.approx(
                eff_before[axis_id]
            )

        # The restored engine's anchor is the configured base, so it recovers too
        _quiet(e2, 400)
        for axis_id in AXIS_IDS:
            assert e2.adaptive_damping.effective_damping(axis_id) == pytest.approx(
                BASE[axis_id], abs=1e-9
            )

    def test_round_trip_before_boost_keeps_base(self):
        e = EquilibriumEngine(enable_adaptive_damping=True)
        e2 = EquilibriumEngine.from_dict(json.loads(json.dumps(e.to_dict())))
        for axis_id in AXIS_IDS:
            assert e2.get_axis(axis_id).damping == pytest.approx(BASE[axis_id])
            assert e2.adaptive_damping.effective_damping(axis_id) == pytest.approx(
                BASE[axis_id]
            )


class TestHealthAndAuditVisibility:
    def test_health_oscillation_component_sees_boosted_axes(self):
        e = EquilibriumEngine(enable_adaptive_damping=True, enable_health_score=True)
        assert e.compute_health()["components"]["oscillation"] == 1.0
        _burst(e)
        comp = e.compute_health()["components"]["oscillation"]
        assert comp < 1.0, (
            "boosted axes must be visible to the oscillation component; "
            "with the latch the component could never leave 1.0"
        )

    def test_batch_event_log_reconstructs_position_before_with_effective_gain(self):
        axis = TensionAxis(
            id="explore_exploit",
            pillar=Pillar.COGNITION,
            pole_left="explore",
            pole_right="exploit",
            default_position=0.0,
            damping=0.4,
        )
        e = EquilibriumEngine(
            axes=[axis],
            enable_adaptive_damping=True,
            enable_event_log=True,
        )
        e._adaptive_damping._effective_damping["explore_exploit"] = 0.9
        before = e.get_axis("explore_exploit").position

        e.apply_feedback_batch([_fb("explore_exploit", 0.2)])

        events = [
            ev
            for ev in e._event_log.events()
            if ev.axis_id == "explore_exploit"
            and ev.event_type == TensionEventType.FEEDBACK_APPLIED
        ]
        assert events
        ev = events[-1]
        # The reconstruction must use the effective gain (0.9), not the static 0.4
        assert ev.position_before == pytest.approx(before)
        assert ev.position_after == pytest.approx(before + 0.2 * 0.1)
