import asyncio

import numpy as np
import pytest
import websockets
import websockets.frames
from xense_client import base_policy as _base_policy
from xense_client import msgpack_numpy

from openpi.serving import websocket_policy_server as server_lib


def _memory_metadata(hist_horizon):
    return {"memory": {"format": "sliding-v2", "hist_horizon": hist_horizon, "hist_interval": 5, "memory_history": 0}}


class _FakePolicy(_base_policy.BasePolicy):
    def __init__(self, hist_horizon=1, *, fail=False, expose_metadata=True):
        if expose_metadata:
            self.metadata = _memory_metadata(hist_horizon)
        self.reset_calls = 0
        self.infer_kwargs = []
        self._fail = fail

    def infer(self, obs, **kwargs):
        self.infer_kwargs.append(kwargs)
        if self._fail:
            raise RuntimeError("boom")
        return {"actions": np.zeros((2, 2), dtype=np.float32), "policy_timing": {"infer_ms": 1.0}}

    def reset_memory_state(self):
        self.reset_calls += 1


class _FakeConnection:
    """Minimal stand-in for a websockets server connection."""

    def __init__(self, port, *requests):
        self.remote_address = ("127.0.0.1", port)
        self._requests = asyncio.Queue()
        for request in requests:
            self.feed(request)
        self.sent = []
        self.closed = None

    def feed(self, request):
        self._requests.put_nowait(request)

    async def send(self, message):
        self.sent.append(message)

    async def recv(self):
        request = await self._requests.get()
        if isinstance(request, BaseException):
            raise request
        return request

    async def close(self, code=websockets.frames.CloseCode.NORMAL_CLOSURE, reason=""):
        self.closed = (code, reason)


def _pack(obs):
    return msgpack_numpy.Packer().pack(obs)


def _closed():
    return websockets.ConnectionClosed(None, None)


def _observation():
    return {"state": np.zeros(2, dtype=np.float32)}


async def _wait_until(predicate):
    for _ in range(50):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition was never met")


def test_memory_policy_serves_one_client_at_a_time():
    async def scenario():
        policy = _FakePolicy(hist_horizon=3)
        server = server_lib.WebsocketPolicyServer(policy, metadata=policy.metadata)
        first = _FakeConnection(1)
        second = _FakeConnection(2)

        first_task = asyncio.create_task(server._handler(first))
        await _wait_until(lambda: server._active_client is first)

        # A concurrent connection is refused without touching the running episode.
        await server._handler(second)
        assert second.closed[0] == websockets.frames.CloseCode.TRY_AGAIN_LATER
        assert second.sent == []
        assert policy.reset_calls == 1
        assert policy.infer_kwargs == []

        first.feed(_pack({**_observation(), "__rtc_kwargs__": {"step": 0, "reset_memory": True}}))
        first.feed(_closed())
        await first_task

        assert server._active_client is None
        assert policy.infer_kwargs == [{"step": 0, "reset_memory": True}]
        assert msgpack_numpy.unpackb(first.sent[0]) == policy.metadata
        response = msgpack_numpy.unpackb(first.sent[1])
        assert "server_timing" in response
        assert response["policy_timing"] == {"infer_ms": 1.0}

        # The slot is free again and the next client is forced into a new episode.
        third = _FakeConnection(3, _pack(_observation()), _closed())
        await server._handler(third)
        assert third.closed is None
        assert policy.reset_calls == 2
        assert len(policy.infer_kwargs) == 2

    asyncio.run(scenario())


def test_memory_slot_is_released_when_inference_fails():
    async def scenario():
        policy = _FakePolicy(hist_horizon=3, fail=True)
        server = server_lib.WebsocketPolicyServer(policy, metadata=policy.metadata)
        connection = _FakeConnection(1, _pack(_observation()))

        with pytest.raises(RuntimeError, match="boom"):
            await server._handler(connection)

        assert connection.closed[0] == websockets.frames.CloseCode.INTERNAL_ERROR
        assert server._active_client is None

    asyncio.run(scenario())


def test_stateless_policy_serves_concurrent_clients():
    async def scenario():
        policy = _FakePolicy(hist_horizon=1)
        server = server_lib.WebsocketPolicyServer(policy, metadata=policy.metadata)
        first = _FakeConnection(1, _pack(_observation()), _closed())
        second = _FakeConnection(2, _pack(_observation()), _closed())

        await asyncio.gather(server._handler(first), server._handler(second))

        assert policy.reset_calls == 0
        assert len(policy.infer_kwargs) == 2
        assert first.closed is None
        assert second.closed is None
        assert server._active_client is None

    asyncio.run(scenario())


def test_memory_mode_falls_back_to_served_metadata():
    wrapped = _FakePolicy(hist_horizon=3, expose_metadata=False)
    assert server_lib.WebsocketPolicyServer(wrapped, metadata=_memory_metadata(3))._single_client
    assert not server_lib.WebsocketPolicyServer(wrapped, metadata=_memory_metadata(1))._single_client
    assert not server_lib.WebsocketPolicyServer(_FakePolicy(hist_horizon=1))._single_client
