"""Offline RTC broker tests using a policy that emulates prefix freezing."""

from dataclasses import dataclass
from queue import Empty
from queue import Queue
import threading

import numpy as np
import pytest

from xense_client import base_policy
from xense_client.rtc_action_chunk_broker import RTCActionChunkBroker


@dataclass
class ChunkRequest:
    prefix: np.ndarray | None
    delay: int
    prediction: np.ndarray
    output: np.ndarray


class FakePolicy(base_policy.BasePolicy):
    def __init__(self, first_length: int = 20, chunk_length: int = 20):
        self.first_length = first_length
        self.chunk_length = chunk_length
        self.episode = 0
        self.step = 0
        self.requests: Queue[ChunkRequest] = Queue()
        self.release_refills = threading.Semaphore(0)

    def infer(self, obs: dict, *, prev_chunk_left_over, inference_delay, execution_horizon) -> dict:
        self.step += 1
        length = self.first_length if self.step == 1 else self.chunk_length
        prediction = np.arange(2 * length, dtype=np.float32).reshape(length, 2) + 100 * self.step + 1000 * self.episode
        output = prediction.copy()
        prefix = None if prev_chunk_left_over is None else prev_chunk_left_over.copy()
        if prefix is not None:
            # Match the sampler's zero padding before applying the freeze mask.
            frozen = min(inference_delay, length)
            available = min(frozen, len(prefix))
            output[:frozen] = 0
            output[:available] = prefix[:available]
        self.requests.put(ChunkRequest(prefix, inference_delay, prediction, output))
        if self.step > 2 and not self.release_refills.acquire(timeout=5):
            raise RuntimeError("Test did not release the refill")
        return {"actions": output}

    def reset(self) -> None:
        self.episode += 1
        self.step = 0


@pytest.fixture
def make_broker(monkeypatch):
    running = []

    def create(policy, **kwargs):
        broker = RTCActionChunkBroker(policy, **kwargs)
        running.append((broker, policy))
        wait = broker._wait_for_first_inference
        monkeypatch.setattr(broker, "_wait_for_first_inference", lambda: wait(timeout=5))
        return broker

    yield create

    for broker, policy in running:
        broker.request_stop()
        policy.release_refills.release()
        broker.stop()


def read_warmup(broker, policy):
    broker.warmup({})
    first = policy.requests.get(timeout=5)
    second = policy.requests.get(timeout=5)
    assert first.prefix is None
    assert second.delay == 0
    return first, second


def test_warmup_pads_short_placeholder_and_preserves_second_prediction(make_broker):
    policy = FakePolicy(first_length=3, chunk_length=8)
    broker = make_broker(policy, action_queue_size_to_get_new_actions=8, max_inference_delay=0)

    first, second = read_warmup(broker, policy)
    assert first.delay == 0
    expected_placeholder = first.prediction[[0, 1, 2, 2, 2, 2, 2, 2]]
    np.testing.assert_array_equal(second.prefix, expected_placeholder)
    with pytest.raises(Empty):
        policy.requests.get(timeout=0.1)
    np.testing.assert_array_equal(broker.infer({})["actions"], second.prediction[0])
    assert policy.requests.get(timeout=5).delay == 0


@pytest.mark.parametrize(("max_delay", "expected_delay"), [(None, 12), (10, 10), (9, 9), (0, 0)])
def test_first_refill_freezes_queue_head_but_merges_at_real_delay(make_broker, max_delay, expected_delay):
    policy = FakePolicy()
    broker = make_broker(
        policy,
        action_queue_size_to_get_new_actions=14,
        default_delay=8,
        delay_margin=4,
        max_inference_delay=max_delay,
        dry_run=True,
    )
    _, second = read_warmup(broker, policy)
    for expected in second.prediction[:6]:
        np.testing.assert_array_equal(broker.infer({})["actions"], expected)
    refill = policy.requests.get(timeout=5)
    assert refill.delay == expected_delay
    np.testing.assert_array_equal(refill.prefix, second.prediction[6:])

    for expected in second.prediction[6:16]:
        np.testing.assert_array_equal(broker.infer({})["actions"], expected)
    policy.release_refills.release()
    policy.requests.get(timeout=5)  # The next refill starts after the merged chunk's metrics are ready.
    expected = second.prediction[16] if expected_delay > 10 else refill.prediction[10]
    result = broker.infer({})
    np.testing.assert_array_equal(result["actions"], expected)
    assert result["rtc_metrics"]["real_delay_steps"] == 10
    assert result["rtc_metrics"]["recent_max_real_delay"] == 10


def test_refill_retries_if_action_is_consumed_during_snapshot(make_broker, monkeypatch):
    policy = FakePolicy()
    broker = make_broker(policy, action_queue_size_to_get_new_actions=4, max_inference_delay=9)
    get_left_over = broker._action_queue.get_left_over
    consumed = []

    def consume_during_snapshot(fixed_length):
        if not consumed:
            consumed.append(broker._action_queue.get())
        return get_left_over(fixed_length)

    monkeypatch.setattr(broker._action_queue, "get_left_over", consume_during_snapshot)
    _, second = read_warmup(broker, policy)
    for expected in second.prediction[:16]:
        np.testing.assert_array_equal(broker.infer({})["actions"], expected)

    refill = policy.requests.get(timeout=5)
    assert refill.delay == 3
    np.testing.assert_array_equal(consumed[0], second.prediction[16])
    np.testing.assert_array_equal(refill.prefix, second.prediction[[17, 18, 19, 19]])


def test_empty_queue_refills_without_frozen_actions(make_broker):
    policy = FakePolicy(chunk_length=4)
    broker = make_broker(policy, action_queue_size_to_get_new_actions=0, max_inference_delay=9)

    _, second = read_warmup(broker, policy)
    for expected in second.prediction:
        np.testing.assert_array_equal(broker.infer({})["actions"], expected)

    refill = policy.requests.get(timeout=5)
    assert refill.delay == 0
    assert refill.prefix.shape == (0, 2)
    policy.release_refills.release()
    np.testing.assert_array_equal(broker.infer({})["actions"], refill.prediction[0])


def test_stop_during_queue_wait_aborts_and_rejects_worker_reuse(make_broker, monkeypatch):
    policy = FakePolicy(chunk_length=1)
    broker = make_broker(policy, action_queue_size_to_get_new_actions=0)
    read_warmup(broker, policy)
    broker.infer({})
    policy.requests.get(timeout=5)  # Refill is blocked on release_refills.

    def empty_at_shutdown():
        assert not broker.stop(join_timeout=0)

    monkeypatch.setattr(broker._action_queue, "get", empty_at_shutdown)
    with pytest.raises(InterruptedError, match="waiting for an action"):
        broker.infer({})
    policy.release_refills.release()
    assert broker.stop()


@pytest.mark.parametrize("seed", [7, 12])
def test_reset_restarts_warmup_and_latency_history(make_broker, seed):
    policy = FakePolicy()
    broker = make_broker(
        policy, action_queue_size_to_get_new_actions=10, default_delay=seed, max_inference_delay=9, dry_run=True
    )

    first, second = read_warmup(broker, policy)
    assert first.delay == min(seed, 9)
    np.testing.assert_array_equal(broker.infer({})["actions"], second.prediction[0])
    broker.reset()
    assert not broker._recent_real_delays

    _, after_reset = read_warmup(broker, policy)
    result = broker.infer({})
    assert result["rtc_metrics"]["inference_seq"] == 1
    assert result["rtc_metrics"]["recent_max_real_delay"] == seed
    assert result["rtc_metrics"]["delay_for_next_infer_steps"] == 9
    np.testing.assert_array_equal(result["actions"], after_reset.prediction[0])
    assert not np.array_equal(result["actions"], second.prediction[0])
