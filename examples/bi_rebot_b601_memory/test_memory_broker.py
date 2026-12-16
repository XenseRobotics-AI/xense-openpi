from typing import override

import numpy as np
import pytest
from xense_client.base_policy import BasePolicy

from examples.bi_rebot_b601_memory.memory_broker import RollingActionChunkBroker


class FakePolicy(BasePolicy):
    """Records the memory controls it receives and returns a chunk that identifies its step."""

    def __init__(self, chunk_horizon=6):
        self.calls = []
        self.chunk_horizon = chunk_horizon

    @override
    def infer(self, obs: dict, *, step: int, reset_memory: bool) -> dict:
        self.calls.append((step, reset_memory))
        # The websocket client writes its inference kwargs into the observation it is given.
        obs["__rtc_kwargs__"] = {"step": step, "reset_memory": reset_memory}
        return {"actions": (100 * step + np.arange(self.chunk_horizon))[:, None]}


def test_fetches_once_per_replan_window_and_discards_remaining_actions():
    inner = FakePolicy()
    broker = RollingActionChunkBroker(inner, replan_steps=3, action_horizon=6)

    actions = []
    for index in range(8):
        action = broker.infer({})
        assert set(action) == {"actions"}
        actions.append(action["actions"].item())
        assert len(inner.calls) == index // 3 + 1

    assert actions == [0, 1, 2, 100, 101, 102, 200, 201]
    assert inner.calls == [(0, True), (1, False), (2, False)]


def test_steps_keep_increasing_across_windows():
    inner = FakePolicy()
    broker = RollingActionChunkBroker(inner, replan_steps=3, action_horizon=6)

    for _ in range(12):
        broker.infer({})

    assert inner.calls == [(0, True), (1, False), (2, False), (3, False)]


def test_warmup_sends_step_zero_reset_and_discards_the_response():
    inner = FakePolicy()
    broker = RollingActionChunkBroker(inner, replan_steps=3, action_horizon=6)
    obs = {"state": 0}

    broker.warmup(obs)

    assert inner.calls == [(0, True)]
    # The caller's observation must not carry the websocket client's kwargs.
    assert obs == {"state": 0}

    # The real first step resets again and executes its own chunk.
    assert [broker.infer(obs)["actions"].item() for _ in range(3)] == [0, 1, 2]
    assert inner.calls == [(0, True), (0, True)]
    assert obs == {"state": 0}


def test_warmup_runs_once_per_episode():
    inner = FakePolicy()
    broker = RollingActionChunkBroker(inner, replan_steps=3, action_horizon=6)

    broker.warmup({})
    broker.warmup({})
    assert inner.calls == [(0, True)]

    broker.reset()
    broker.warmup({})
    assert inner.calls == [(0, True), (0, True)]


def test_reset_discards_a_partly_executed_chunk_and_restarts_step():
    inner = FakePolicy()
    broker = RollingActionChunkBroker(inner, replan_steps=3, action_horizon=6)
    assert broker.infer({})["actions"].item() == 0
    broker.reset()
    assert [broker.infer({})["actions"].item() for _ in range(4)] == [0, 1, 2, 100]
    assert inner.calls == [(0, True), (0, True), (1, False)]


@pytest.mark.parametrize("replan_steps", [0, 7])
def test_rejects_invalid_replan_window(replan_steps):
    with pytest.raises(ValueError, match="replan_steps"):
        RollingActionChunkBroker(FakePolicy(), replan_steps=replan_steps, action_horizon=6)


@pytest.mark.parametrize("chunk_horizon", [0, 2, 4])
def test_rejects_short_or_indivisible_server_chunks(chunk_horizon):
    inner = FakePolicy(chunk_horizon=chunk_horizon)
    broker = RollingActionChunkBroker(inner, replan_steps=3, action_horizon=6)
    with pytest.raises(ValueError, match="positive multiple of replan_steps"):
        broker.infer({})
