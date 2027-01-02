"""Tests for the rate bound and the fail-closed dof check (DEP-074).

Direction 15 P2: the enforcer was a stateless position box.  Two consecutive
commands -1 and +1 were both inside the box and the step (2.0 in one control
tick) passed with ``was_clamped False``; a command whose dof did not match the
limits was returned *unclamped* with ``was_clamped False``.

These tests pin:

* the legacy default is unchanged — no ``max_velocity`` means no rate bound,
  no state, no ``dt`` needed, ``was_clamped False`` on a full-range step;
* ``JointLimits.max_velocity`` (units/s per joint) bounds the per-tick delta to
  ``max_velocity * dt``: the first call only establishes the reference, later
  calls clamp to ``reference +/- max_delta`` with ``was_clamped True`` and
  ``clamp_reason "rate"``;
* the reference is the previous *commanded* (post-clamp) value; ``reset()``
  forgets it; the reference is per-joint;
* a rate bound and the position box both bind -> ``clamp_reason
  "rate+position"``; a position-only clamp -> ``"position"``;
* a rate bound without a usable ``dt`` is refused (``ValueError``), and
  ``max_velocity`` is validated at construction (dof, non-negative);
* a dof mismatch raises ``DofMismatchError`` naming both dof counts instead of
  returning the command unclamped;
* the layer passes its control period: a bounded ``ReflexLayer`` emits a
  stream whose step is at most ``max_velocity / control_freq``, while an
  unbounded layer is bit-identical to the pre-074 stream;
* the exit question: a -1 -> +1 step at 100 Hz clamps to the per-tick delta
  with ``was_clamped True`` and the 4-dof/2-limit call refuses.
"""

from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError

from isonome.core.layers.reflex import (
    DofMismatchError,
    ReflexLayer,
    SafetyEnforcer,
)
from isonome.core.state import (
    CorrectedMotorCommand,
    JointLimits,
    MotorCommand,
    SafeMotorCommand,
)

DT = 0.01  # 100 Hz
RATE = 1.0  # units / s


def _limits(max_velocity: float | list[float] | None = None) -> JointLimits:
    kwargs: dict = {
        "lower": torch.tensor([-1.0, -1.0]),
        "upper": torch.tensor([1.0, 1.0]),
    }
    if max_velocity is not None:
        if isinstance(max_velocity, (int, float)):
            max_velocity = [float(max_velocity)] * 2
        kwargs["max_velocity"] = torch.tensor(max_velocity, dtype=torch.float32)
    return JointLimits(**kwargs)


def _cmd(values: list[float]) -> MotorCommand:
    return MotorCommand(command=torch.tensor(values))


# ---------------------------------------------------------------------------
# legacy default — bit-identical, stateless, no dt required
# ---------------------------------------------------------------------------


class TestLegacyDefault:
    def test_full_range_step_still_passes_unclamped(self) -> None:
        enforcer = SafetyEnforcer()
        limits = _limits()
        first = enforcer.enforce(_cmd([-1.0, -1.0]), limits)
        second = enforcer.enforce(_cmd([1.0, 1.0]), limits)
        assert float((second.command - first.command).abs().max()) == pytest.approx(2.0)
        assert first.was_clamped is False and second.was_clamped is False
        assert first.clamp_reason is None and second.clamp_reason is None

    def test_default_enforcer_keeps_no_reference(self) -> None:
        enforcer = SafetyEnforcer()
        enforcer.enforce(_cmd([-1.0, -1.0]), _limits())
        enforcer.enforce(_cmd([1.0, 1.0]), _limits())
        assert enforcer.previous_command is None

    def test_position_clamp_still_clamps_and_names_the_reason(self) -> None:
        out = SafetyEnforcer().enforce(_cmd([2.0, -3.0]), _limits())
        assert [round(float(v), 6) for v in out.command] == [1.0, -1.0]
        assert out.was_clamped is True
        assert out.clamp_reason == "position"

    def test_position_only_clamp_is_bit_identical_to_torch_clamp(self) -> None:
        cmd = torch.tensor([0.25, -7.5])
        limits = _limits()
        out = SafetyEnforcer().enforce(MotorCommand(command=cmd), limits)
        assert torch.equal(out.command, torch.clamp(cmd, limits.lower, limits.upper))

    def test_no_limits_is_a_pass_through(self) -> None:
        cmd = torch.tensor([3.5, -4.5])
        out = SafetyEnforcer().enforce(MotorCommand(command=cmd), None)
        assert torch.equal(out.command, cmd)
        assert out.was_clamped is False and out.clamp_reason is None

    def test_safe_command_reason_defaults_to_none(self) -> None:
        assert SafeMotorCommand(command=torch.zeros(2)).clamp_reason is None


# ---------------------------------------------------------------------------
# the rate bound
# ---------------------------------------------------------------------------


class TestRateBound:
    def test_first_call_only_establishes_the_reference(self) -> None:
        enforcer = SafetyEnforcer()
        limits = _limits(RATE)
        first = enforcer.enforce(_cmd([0.9, 0.9]), limits, dt=DT)
        assert [round(float(v), 6) for v in first.command] == [0.9, 0.9]
        assert first.was_clamped is False
        assert first.clamp_reason is None

    def test_exit_question_step_clamps_to_the_per_tick_delta(self) -> None:
        enforcer = SafetyEnforcer()
        limits = _limits(RATE)
        enforcer.enforce(_cmd([-1.0, -1.0]), limits, dt=DT)
        step = enforcer.enforce(_cmd([1.0, 1.0]), limits, dt=DT)
        assert [round(float(v), 6) for v in step.command] == [-0.99, -0.99]
        assert step.was_clamped is True
        assert step.clamp_reason == "rate"
        assert float((step.command - torch.tensor([-1.0, -1.0])).abs().max()) == (
            pytest.approx(RATE * DT)
        )

    def test_reverse_step_is_bounded_too(self) -> None:
        enforcer = SafetyEnforcer()
        limits = _limits(RATE)
        enforcer.enforce(_cmd([-1.0, -1.0]), limits, dt=DT)
        enforcer.enforce(_cmd([1.0, 1.0]), limits, dt=DT)
        # from -0.99 a step back toward +0.5 is bounded to one tick again
        back = enforcer.enforce(_cmd([0.5, 0.5]), limits, dt=DT)
        assert [round(float(v), 6) for v in back.command] == [-0.98, -0.98]
        assert back.clamp_reason == "rate"

    def test_step_at_exactly_the_bound_is_not_clamped(self) -> None:
        enforcer = SafetyEnforcer()
        limits = _limits(RATE)
        enforcer.enforce(_cmd([0.0, 0.0]), limits, dt=DT)
        out = enforcer.enforce(_cmd([0.01, -0.01]), limits, dt=DT)
        assert out.was_clamped is False
        assert [round(float(v), 6) for v in out.command] == [0.01, -0.01]

    def test_bound_is_per_joint(self) -> None:
        enforcer = SafetyEnforcer()
        limits = _limits([0.5, 2.0])
        enforcer.enforce(_cmd([-1.0, -1.0]), limits, dt=DT)
        out = enforcer.enforce(_cmd([1.0, 1.0]), limits, dt=DT)
        assert [round(float(v), 6) for v in out.command] == [-0.995, -0.98]
        assert out.clamp_reason == "rate"

    def test_reference_is_the_previous_commanded_value(self) -> None:
        # the reference is what was *commanded* (post position clamp), not what
        # was requested: after the wall at 1.0, a -1.0 request can step 0.01
        enforcer = SafetyEnforcer()
        limits = _limits(RATE)
        enforcer.enforce(_cmd([1.0, 1.0]), limits, dt=DT)
        at_wall = enforcer.enforce(_cmd([9.0, 9.0]), limits, dt=DT)
        assert [round(float(v), 6) for v in at_wall.command] == [1.0, 1.0]
        # the request was over the rate bound *and* the box -> both reasons
        assert at_wall.clamp_reason == "rate+position"
        down = enforcer.enforce(_cmd([-1.0, -1.0]), limits, dt=DT)
        assert [round(float(v), 6) for v in down.command] == [0.99, 0.99]

    def test_rate_and_position_can_both_bind(self) -> None:
        enforcer = SafetyEnforcer()
        limits = _limits(500.0)  # max_delta 5.0 > the 2.0-wide box
        enforcer.enforce(_cmd([1.0, 1.0]), limits, dt=DT)
        out = enforcer.enforce(_cmd([10.0, 10.0]), limits, dt=DT)
        assert [round(float(v), 6) for v in out.command] == [1.0, 1.0]
        assert out.was_clamped is True
        assert out.clamp_reason == "rate+position"

    def test_reset_forgets_the_reference(self) -> None:
        enforcer = SafetyEnforcer()
        limits = _limits(RATE)
        enforcer.enforce(_cmd([-1.0, -1.0]), limits, dt=DT)
        enforcer.reset()
        out = enforcer.enforce(_cmd([1.0, 1.0]), limits, dt=DT)
        assert [round(float(v), 6) for v in out.command] == [1.0, 1.0]
        assert out.was_clamped is False

    def test_previous_command_is_a_copy(self) -> None:
        enforcer = SafetyEnforcer()
        enforcer.enforce(_cmd([0.25, 0.25]), _limits(RATE), dt=DT)
        snapshot = enforcer.previous_command
        assert snapshot is not None
        snapshot[0] = 99.0
        again = enforcer.previous_command
        assert again is not None and float(again[0]) == pytest.approx(0.25)

    def test_reference_is_tracked_only_when_a_bound_is_declared(self) -> None:
        lim = _limits(RATE)
        enforcer = SafetyEnforcer()
        enforcer.enforce(_cmd([0.0, 0.0]), lim, dt=DT)
        assert enforcer.previous_command is not None
        # an unbounded call does not advance the stored reference
        before = enforcer.previous_command
        enforcer.enforce(_cmd([0.5, 0.5]), _limits(), dt=DT)
        assert enforcer.previous_command is not None
        assert torch.equal(enforcer.previous_command, before)


# ---------------------------------------------------------------------------
# a bound must be usable — dt and construction checks
# ---------------------------------------------------------------------------


class TestBoundValidation:
    def test_missing_dt_is_refused(self) -> None:
        with pytest.raises(ValueError, match="pass dt"):
            SafetyEnforcer().enforce(_cmd([0.0, 0.0]), _limits(RATE))

    @pytest.mark.parametrize("bad_dt", [0.0, -0.01])
    def test_non_positive_dt_is_refused(self, bad_dt: float) -> None:
        with pytest.raises(ValueError, match="dt must be positive"):
            SafetyEnforcer().enforce(_cmd([0.0, 0.0]), _limits(RATE), dt=bad_dt)

    def test_dt_is_not_needed_without_a_bound(self) -> None:
        out = SafetyEnforcer().enforce(_cmd([0.0, 0.0]), _limits())
        assert out.was_clamped is False

    def test_max_velocity_dof_must_match_the_limits(self) -> None:
        with pytest.raises(ValidationError, match=r"max_velocity shape \(3,\)"):
            JointLimits(
                lower=torch.tensor([-1.0, -1.0]),
                upper=torch.tensor([1.0, 1.0]),
                max_velocity=torch.tensor([1.0, 1.0, 1.0]),
            )

    def test_negative_max_velocity_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="non-negative"):
            _limits([1.0, -0.5])

    def test_model_dump_carries_the_bound_only_when_set(self) -> None:
        plain = _limits().model_dump()
        assert "max_velocity" not in plain
        bounded = _limits([0.5, 1.0]).model_dump()
        assert bounded["max_velocity"] == [0.5, 1.0]
        assert bounded["lower"] == [-1.0, -1.0]


# ---------------------------------------------------------------------------
# fail closed on a dof mismatch
# ---------------------------------------------------------------------------


class TestDofMismatch:
    def test_4dof_command_against_2wide_limits_raises(self) -> None:
        with pytest.raises(DofMismatchError) as exc:
            SafetyEnforcer().enforce(_cmd([5.0, 5.0, 5.0, 5.0]), _limits())
        message = str(exc.value)
        assert "4 joints" in message and "2" in message
        assert "refusing" in message

    def test_mismatch_is_a_value_error(self) -> None:
        assert issubclass(DofMismatchError, ValueError)
        with pytest.raises(ValueError):
            SafetyEnforcer().enforce(_cmd([5.0, 5.0, 5.0, 5.0]), _limits())

    def test_mismatch_with_a_bound_declared_still_raises(self) -> None:
        with pytest.raises(DofMismatchError):
            SafetyEnforcer().enforce(_cmd([5.0, 5.0, 5.0, 5.0]), _limits(RATE), dt=DT)

    def test_mismatch_does_not_advance_the_reference(self) -> None:
        enforcer = SafetyEnforcer()
        limits = _limits(RATE)
        enforcer.enforce(_cmd([0.0, 0.0]), limits, dt=DT)
        with pytest.raises(DofMismatchError):
            enforcer.enforce(_cmd([1.0, 1.0, 1.0]), limits, dt=DT)
        assert enforcer.previous_command is not None
        assert [round(float(v), 6) for v in enforcer.previous_command] == [0.0, 0.0]

    def test_no_limits_means_nothing_to_compare(self) -> None:
        out = SafetyEnforcer().enforce(_cmd([5.0, 5.0, 5.0, 5.0]), None)
        assert [round(float(v), 6) for v in out.command] == [5.0, 5.0, 5.0, 5.0]
        assert out.was_clamped is False


# ---------------------------------------------------------------------------
# the layer passes its control period
# ---------------------------------------------------------------------------


def _layer(
    max_velocity: float | None = None, control_freq: float = 100.0
) -> ReflexLayer:
    layer = ReflexLayer(
        frequency_hz=control_freq, control_freq=control_freq, policy_freq=1.0
    )
    layer.set_joint_limits(_limits(max_velocity))
    return layer


def _stream(layer: ReflexLayer) -> list[float]:
    chunk = torch.tensor([[-1.0, -1.0], [1.0, 1.0]])
    safe = layer.process(CorrectedMotorCommand(commands=chunk, robot_hash="test"))
    return [float(s.command[0]) for s in safe]


class TestLayerWiring:
    def test_layer_uses_control_freq_as_dt(self) -> None:
        # 1 unit/s at 100 Hz -> 0.01 per sample through the layer
        values = _stream(_layer(RATE))
        steps = [abs(values[i] - values[i - 1]) for i in range(1, len(values))]
        assert max(steps) == pytest.approx(RATE / 100.0, abs=1e-6)

    def test_layer_stream_is_rate_limited_not_the_full_ramp(self) -> None:
        values = _stream(_layer(RATE))
        assert len(values) == 200
        assert values[0] == pytest.approx(-1.0)
        # 199 bounded steps of 0.01 from -1.0 end 0.01 short of the waypoint
        assert values[-1] == pytest.approx(-1.0 + 199 * RATE / 100.0, abs=1e-5)

    def test_unbounded_layer_stream_is_unchanged(self) -> None:
        values = _stream(_layer())
        assert len(values) == 200
        assert values[0] == pytest.approx(-1.0)
        assert values[-1] == pytest.approx(1.0)
        steps = [abs(values[i] - values[i - 1]) for i in range(1, len(values))]
        assert max(steps) == pytest.approx(0.02, abs=1e-6)

    def test_layer_rate_scales_with_the_control_frequency(self) -> None:
        # 1 unit/s at 10 Hz -> 0.1 per sample, so the ramp completes sooner
        values = _stream(_layer(RATE, control_freq=10.0))
        steps = [abs(values[i] - values[i - 1]) for i in range(1, len(values))]
        assert max(steps) == pytest.approx(RATE / 10.0, abs=1e-6)

    def test_layer_refuses_a_mismatched_chunk(self) -> None:
        layer = _layer()
        chunk = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        with pytest.raises(DofMismatchError):
            layer.process(CorrectedMotorCommand(commands=chunk, robot_hash="test"))

    def test_layer_clamped_count_tracks_the_bound(self) -> None:
        layer = _layer(RATE)
        chunk = torch.tensor([[-1.0, -1.0], [1.0, 1.0]])
        safe = layer.process(CorrectedMotorCommand(commands=chunk, robot_hash="test"))
        assert sum(1 for s in safe if s.was_clamped) == 199
        assert all(s.clamp_reason == "rate" for s in safe if s.was_clamped)
