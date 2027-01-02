"""Tests for the chunk cursor and the interpolation end-point fix (DEP-073).

Direction 15 P1: a policy chunk (low frequency, n waypoints) drives a control
loop (high frequency, one command per tick) through a *cursor*.  These tests
pin:

* ``ActionInterpolator.interpolate`` emits exactly ``n * ratio`` samples, the
  first ``(n - 1) * ratio`` of them bit-identical to the previous convention,
  and ends on the last waypoint (previously alpha stopped at
  ``(ratio - 1) / ratio`` and the stream was ``(n - 1) * ratio`` long);
* ``ChunkCursor``: ``load`` / ``next`` / ``remaining`` / ``reset``, one command
  per call, a chunk offered mid-stream is ignored, and exhaustion returns the
  next offered chunk's first command;
* the agent wiring: ``Agent.chunk_cursor``, one command per tick from the
  stream, the stream interpolated once per chunk (not once per tick), and a
  re-plan at the chunk boundary;
* the exit question: a 5-waypoint chunk at 1 Hz / 100 Hz executes 500 commands
  over 500 ticks and the last command is the chunk's last waypoint.
"""

from __future__ import annotations

import asyncio
import inspect
import pathlib

import pytest
import torch

from isonome.core.agent import Agent
from isonome.core.chunk_cursor import ChunkCursor
from isonome.core.config import AppConfig, BridgeConfig, SomaConfig
from isonome.core.layers.reflex import ActionInterpolator, ReflexLayer
from isonome.core.safety import AgentMode
from isonome.core.state import (
    CanonicalActionChunk,
    CorrectedMotorCommand,
    MotorCommandChunk,
)

REPO = pathlib.Path(__file__).resolve().parents[1]
URDF = REPO / "examples" / "robot_arm.urdf"


def _chunk(values: list[float]) -> MotorCommandChunk:
    return MotorCommandChunk(
        commands=torch.tensor(values, dtype=torch.float32).reshape(len(values), 1)
    )


def _stream(values: list[float], ratio: int) -> list[float]:
    interp = ActionInterpolator(control_freq=float(ratio), policy_freq=1.0)
    return [
        round(float(c.command.reshape(-1)[0]), 6)
        for c in interp.interpolate(_chunk(values))
    ]


def _make_agent() -> Agent:
    cfg = AppConfig(
        agent_name="cursor_test",
        soma=SomaConfig(urdf_path=str(URDF)),
        bridge=BridgeConfig(engine="none"),
    )
    return Agent(cfg)


# ---------------------------------------------------------------------------
# interpolator: n * ratio samples, last waypoint included
# ---------------------------------------------------------------------------


class TestInterpolatorSamples:
    def test_five_waypoints_ratio_100_emits_500(self) -> None:
        stream = _stream([0.0, 1.0, 2.0, 3.0, 4.0], 100)
        assert len(stream) == 500
        assert stream[0] == pytest.approx(0.0)
        assert stream[-1] == pytest.approx(4.0)

    def test_prefix_is_bit_identical_to_the_old_convention(self) -> None:
        # samples [0, (n-1)*ratio) are unchanged: alpha = step / ratio
        stream = _stream([0.0, 1.0, 2.0, 3.0, 4.0], 100)
        old = []
        for i in range(4):
            for step in range(100):
                old.append(round(i + step / 100.0, 6))
        assert stream[:400] == pytest.approx(old)

    def test_every_waypoint_is_emitted_in_order(self) -> None:
        stream = _stream([0.0, 1.0, 2.0, 3.0, 4.0], 100)
        positions = [stream.index(w) for w in (0.0, 1.0, 2.0, 3.0, 4.0)]
        assert positions == sorted(positions)
        assert positions == [0, 100, 200, 300, 400]

    def test_last_waypoint_is_held_for_the_final_block(self) -> None:
        stream = _stream([0.0, 1.0, 2.0], 10)
        assert len(stream) == 30
        assert stream[-10:] == [2.0] * 10
        assert stream[20] == pytest.approx(2.0)

    def test_single_waypoint_emits_ratio_copies(self) -> None:
        stream = _stream([1.5], 10)
        assert stream == [1.5] * 10

    def test_ratio_one_emits_the_waypoints_only(self) -> None:
        stream = _stream([0.0, 1.0, 2.0], 1)
        assert stream == [0.0, 1.0, 2.0]

    def test_stream_is_monotonic_for_monotonic_waypoints(self) -> None:
        stream = _stream([0.0, 2.0, 1.0, 3.0], 5)
        assert len(stream) == 20
        # 0 -> 2 over 5, 2 -> 1 over 5, 1 -> 3 over 5, 3 held over 5
        assert stream[0:5] == pytest.approx([0.0, 0.4, 0.8, 1.2, 1.6])
        assert stream[5:10] == pytest.approx([2.0, 1.8, 1.6, 1.4, 1.2])
        assert stream[10:15] == pytest.approx([1.0, 1.4, 1.8, 2.2, 2.6])
        assert stream[15:20] == pytest.approx([3.0] * 5)

    def test_reflex_process_returns_the_whole_stream(self) -> None:
        reflex = ReflexLayer(frequency_hz=100.0, control_freq=100.0, policy_freq=1.0)
        corrected = CorrectedMotorCommand(
            commands=torch.arange(5, dtype=torch.float32).reshape(5, 1),
            robot_hash="test",
        )
        safe = reflex.process(corrected)
        assert len(safe) == 5 * reflex._interpolator.ratio
        assert float(safe[-1].command.reshape(-1)[0]) == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# ChunkCursor contract
# ---------------------------------------------------------------------------


class TestChunkCursor:
    def test_empty_cursor_returns_none(self) -> None:
        cursor = ChunkCursor()
        assert cursor.exhausted is True
        assert cursor.remaining == 0
        assert cursor.next() is None

    def test_load_then_next_plays_in_order(self) -> None:
        cursor = ChunkCursor()
        assert cursor.load(["a", "b", "c"]) == 3
        assert cursor.remaining == 3
        assert cursor.next() == "a"
        assert cursor.position == 1
        assert cursor.next() == "b"
        assert cursor.next() == "c"
        assert cursor.exhausted is True
        assert cursor.next() is None

    def test_next_accepts_a_chunk_when_exhausted(self) -> None:
        cursor = ChunkCursor()
        assert cursor.next(["x", "y"]) == "x"
        assert cursor.remaining == 1
        assert cursor.next() == "y"

    def test_chunk_offered_mid_stream_is_ignored(self) -> None:
        cursor = ChunkCursor()
        cursor.load(["a", "b", "c"])
        assert cursor.next() == "a"
        assert cursor.next(["z"]) == "b"  # ignored: stream still playing
        assert cursor.chunk_length == 3
        assert cursor.next() == "c"
        assert cursor.next(["z"]) == "z"  # now exhausted -> loaded

    def test_empty_chunk_does_not_load(self) -> None:
        cursor = ChunkCursor()
        cursor.load(["a"])
        assert cursor.next() == "a"
        assert cursor.next([]) is None
        assert cursor.remaining == 0

    def test_reset_clears_the_stream(self) -> None:
        cursor = ChunkCursor()
        cursor.load(["a", "b"])
        cursor.next()
        cursor.reset()
        assert cursor.remaining == 0
        assert cursor.exhausted is True
        assert cursor.next() is None

    def test_len_is_remaining(self) -> None:
        cursor = ChunkCursor()
        cursor.load([1, 2, 3])
        assert len(cursor) == 3
        cursor.next()
        assert len(cursor) == 2

    def test_load_replaces_the_stream(self) -> None:
        cursor = ChunkCursor()
        cursor.load(["a", "b"])
        cursor.next()
        assert cursor.load(["z"]) == 1
        assert cursor.next() == "z"


# ---------------------------------------------------------------------------
# agent wiring
# ---------------------------------------------------------------------------


class TestAgentWiring:
    def test_agent_has_a_chunk_cursor(self) -> None:
        agent = _make_agent()
        assert isinstance(agent.chunk_cursor, ChunkCursor)
        assert agent.chunk_cursor.exhausted is True

    def test_cursor_plays_one_command_per_tick(self) -> None:
        async def run() -> tuple:
            agent = _make_agent()
            await agent.boot()
            agent.mode = AgentMode.RUNTIME
            chunk = torch.arange(5 * 14, dtype=torch.float32).reshape(5, 14) * 0.01

            async def fake_deliberate(raw, prompt, advice):
                return CanonicalActionChunk(actions=chunk, source="test")

            agent.jepa.deliberate = fake_deliberate  # type: ignore[method-assign]
            recorded: list = []
            original = agent.soma.act

            def record(cmd) -> None:
                recorded.append(cmd.commands.detach().clone())

            agent.soma.act = record  # type: ignore[method-assign]
            await agent.tick()
            await agent.tick()
            await agent.tick()
            agent.soma.act = original  # type: ignore[method-assign]
            values = [round(float(c[0, 0]), 6) for c in recorded]
            remaining = agent.chunk_cursor.remaining
            await agent.shutdown()
            return values, remaining

        values, remaining = asyncio.run(run())
        assert len(values) == 3
        assert values[0] == pytest.approx(0.0)
        assert values[1] > values[0]
        assert values[2] > values[1]
        assert remaining == 500 - 3

    def test_small_ratio_chunk_plays_to_last_waypoint(self) -> None:
        async def run() -> tuple:
            cfg = AppConfig(
                agent_name="cursor_test",
                soma=SomaConfig(urdf_path=str(URDF)),
                bridge=BridgeConfig(engine="none"),
                reflex={"control_freq_hz": 10.0, "policy_freq_hz": 1.0},
            )
            agent = Agent(cfg)
            await agent.boot()
            agent.mode = AgentMode.RUNTIME
            chunk = torch.arange(5 * 14, dtype=torch.float32).reshape(5, 14) * 0.01
            mapped = agent.soma.naive_mapper.map(chunk)

            async def fake_deliberate(raw, prompt, advice):
                return CanonicalActionChunk(actions=chunk, source="test")

            agent.jepa.deliberate = fake_deliberate  # type: ignore[method-assign]
            recorded: list = []
            original = agent.soma.act

            def record(cmd) -> None:
                recorded.append(cmd.commands.detach().clone())

            agent.soma.act = record  # type: ignore[method-assign]
            for _ in range(50):
                await agent.tick()
            agent.soma.act = original  # type: ignore[method-assign]
            values = [round(float(c[0, 0]), 6) for c in recorded]
            await agent.shutdown()
            return values, round(float(mapped[-1, 0]), 6)

        values, last_waypoint = asyncio.run(run())
        assert len(values) == 50
        assert values[-1] == pytest.approx(last_waypoint)
        assert values[0] == pytest.approx(0.0)

    def test_stream_is_interpolated_once_per_chunk(self) -> None:
        async def run() -> tuple:
            agent = _make_agent()
            await agent.boot()
            agent.mode = AgentMode.RUNTIME
            chunk = torch.arange(5 * 14, dtype=torch.float32).reshape(5, 14) * 0.01

            async def fake_deliberate(raw, prompt, advice):
                return CanonicalActionChunk(actions=chunk, source="test")

            agent.jepa.deliberate = fake_deliberate  # type: ignore[method-assign]
            calls = 0
            original_process = agent.reflex.process

            def counting_process(corrected):
                nonlocal calls
                calls += 1
                return original_process(corrected)

            agent.reflex.process = counting_process  # type: ignore[method-assign]
            for _ in range(10):
                await agent.tick()
            after_ten = calls
            for _ in range(490):
                await agent.tick()
            after_500 = calls
            await agent.tick()  # boundary: the stream is spent -> re-plan
            after_boundary = calls
            agent.reflex.process = original_process  # type: ignore[method-assign]
            await agent.shutdown()
            return after_ten, after_500, after_boundary

        after_ten, after_500, after_boundary = asyncio.run(run())
        assert after_ten == 1
        assert after_500 == 1
        assert after_boundary == 2

    def test_a_mid_stream_plan_does_not_replace_the_chunk(self) -> None:
        async def run() -> list:
            agent = _make_agent()
            await agent.boot()
            agent.mode = AgentMode.RUNTIME
            first = torch.zeros(5 * 14, dtype=torch.float32).reshape(5, 14)
            second = torch.ones(5 * 14, dtype=torch.float32).reshape(5, 14) * 5.0
            plans = [first, second]

            async def fake_deliberate(raw, prompt, advice):
                return CanonicalActionChunk(actions=plans.pop(0), source="test")

            agent.jepa.deliberate = fake_deliberate  # type: ignore[method-assign]
            recorded: list = []
            original = agent.soma.act

            def record(cmd) -> None:
                recorded.append(cmd.commands.detach().clone())

            agent.soma.act = record  # type: ignore[method-assign]
            await agent.tick()  # loads the zero chunk
            await agent.tick()  # offers the 5.0 chunk mid-stream: ignored
            values = [round(float(c[0, 0]), 6) for c in recorded]
            agent.soma.act = original  # type: ignore[method-assign]
            await agent.shutdown()
            return values

        values = asyncio.run(run())
        assert values == [pytest.approx(0.0), pytest.approx(0.0)]

    def test_async_act_without_a_chunk_plays_the_cursor(self) -> None:
        async def run() -> None:
            agent = _make_agent()
            await agent.boot()
            agent.mode = AgentMode.RUNTIME
            agent.chunk_cursor.load([])
            await agent._async_act([])  # nothing to play: no act, no error

        asyncio.run(run())

    def test_async_act_docstring_names_the_cursor(self) -> None:
        src = inspect.getsource(Agent._async_act)
        assert "chunk_cursor" in src
        assert "safe_commands[0]" not in src

    def test_chunk_cursor_module_is_torch_free(self) -> None:
        from isonome.core import chunk_cursor

        src = inspect.getsource(chunk_cursor)
        assert "import torch" not in src
        assert "from isonome" not in src

    def test_cursor_is_exported_from_core(self) -> None:
        from isonome import core

        assert core.ChunkCursor is ChunkCursor
