"""Exercise the shared RTC broker with in-process policies and no transport."""

from concurrent.futures import ThreadPoolExecutor
import threading
from unittest.mock import Mock

import numpy as np
import pytest

from xense_client import rtc_action_chunk_broker
from xense_client.rtc_action_chunk_broker import RTCActionChunkBroker


def action_chunk(start=0, prefix=None, delay=0):
    actions = np.broadcast_to(np.arange(start, start + 50)[:, None], (50, 58)).copy()
    if prefix is not None:
        actions[:delay] = prefix[:delay]
    return {"actions": actions}


def warmup_reply(obs, *, prev_chunk_left_over, inference_delay, execution_horizon):
    return action_chunk(0 if prev_chunk_left_over is None else 100, prev_chunk_left_over, inference_delay)


@pytest.mark.parametrize(("kwargs", "first"), [({}, 30), ({"fail_fast": True}, 0)])
def test_warmup_uses_requested_delay_and_chooses_correct_prefix(kwargs, first):
    policy = Mock(infer=Mock(side_effect=warmup_reply))
    broker = RTCActionChunkBroker(policy, frequency_hz=30, execution_horizon=50, default_delay=4, **kwargs)
    try:
        broker.reset()
        broker.warmup({"step": 0})
        policy.reset.assert_called_once()
        phase1, phase2 = policy.infer.call_args_list
        assert phase1.kwargs == {"prev_chunk_left_over": None, "inference_delay": 4, "execution_horizon": 50}
        assert phase2.kwargs["inference_delay"] == 4
        assert phase2.kwargs["execution_horizon"] == 50
        assert phase2.kwargs["prev_chunk_left_over"].shape == (20, 58)
        np.testing.assert_array_equal(phase2.kwargs["prev_chunk_left_over"][:, 0], np.arange(first, first + 20))
        executed = [broker.infer({"step": step})["actions"][0] for step in range(5)]
        assert executed == [*range(first, first + 4), 104]
    finally:
        broker.stop()


def test_fail_fast_snapshots_prefix_and_merges_at_count_consumed_during_rpc(monkeypatch):
    snapshot_started = threading.Event()
    finish_snapshot = threading.Event()
    pop_started = threading.Event()
    rpc_started = threading.Event()
    response_ready = threading.Event()
    merged = threading.Event()

    def infer(obs, **kwargs):
        if policy.infer.call_count < 3:
            return warmup_reply(obs, **kwargs)
        rpc_started.set()
        assert response_ready.wait(2)
        return action_chunk(1000, kwargs["prev_chunk_left_over"], kwargs["inference_delay"])

    policy = Mock(infer=Mock(side_effect=infer))
    broker = RTCActionChunkBroker(policy, frequency_hz=30, fail_fast=True)
    queue = broker._action_queue
    get_left_over = queue.get_left_over
    merge = queue.merge

    def pause_snapshot(*args, **kwargs):
        snapshot_started.set()
        assert finish_snapshot.wait(2)
        return get_left_over(*args, **kwargs)

    def signal_merge(**kwargs):
        merge(**kwargs)
        if policy.infer.call_count == 3:
            merged.set()

    def pop_during_snapshot():
        pop_started.set()
        return broker.infer({"step": 30})["actions"][0]

    monkeypatch.setattr(queue, "get_left_over", pause_snapshot)
    monkeypatch.setattr(queue, "merge", signal_merge)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            broker.warmup({})
            for step in range(30):
                broker.infer({"step": step})
            assert snapshot_started.wait(2)
            next_action = pool.submit(pop_during_snapshot)
            assert pop_started.wait(2)
            assert not next_action.done()
            finish_snapshot.set()
            assert rpc_started.wait(2)
            assert next_action.result(timeout=2) == 130
            prefix = policy.infer.call_args.kwargs["prev_chunk_left_over"]
            np.testing.assert_array_equal(prefix[:, 0], np.arange(130, 150))
            assert broker.infer({"step": 31})["actions"][0] == 131
            response_ready.set()
            assert merged.wait(2)
            # 2 actions were popped during the request, even though delay was estimated at 6.
            assert [broker.infer({})["actions"][0] for _ in range(5)] == [132, 133, 134, 135, 1006]
        finally:
            finish_snapshot.set()
            response_ready.set()
            broker.stop()


@pytest.mark.parametrize(
    ("fail_fast", "delay_cap", "consumed", "sent_delay"),
    [(True, 9, 9, 9), (True, 9, 12, 9), (False, None, 12, 11)],
    ids=["clipped-and-merged", "clipped-and-rejected", "legacy-uncapped-merge"],
)
def test_refill_delay_cap_and_merge_policy(monkeypatch, fail_fast, delay_cap, consumed, sent_delay):
    rpc_started = threading.Event()
    response_ready = threading.Event()
    merged = threading.Event()
    logger = Mock(spec=rtc_action_chunk_broker.logger)
    monkeypatch.setattr(rtc_action_chunk_broker, "logger", logger)
    warning = getattr(logger, "warning", None) or logger.warn

    def infer(obs, **kwargs):
        if policy.infer.call_count < 3:
            return warmup_reply(obs, **kwargs)
        rpc_started.set()
        assert response_ready.wait(2)
        return action_chunk(1000, kwargs["prev_chunk_left_over"], kwargs["inference_delay"])

    policy = Mock(infer=Mock(side_effect=infer))
    cap_option = {} if delay_cap is None else {"max_inference_delay": delay_cap}
    broker = RTCActionChunkBroker(policy, fail_fast=fail_fast, delay_margin=7, dry_run=True, **cap_option)
    queue = broker._action_queue
    merge = queue.merge

    def signal_merge(**kwargs):
        merge(**kwargs)
        if policy.infer.call_count == 3:
            merged.set()

    monkeypatch.setattr(queue, "merge", signal_merge)
    try:
        broker.warmup({})
        assert [call.kwargs["inference_delay"] for call in policy.infer.call_args_list] == [4, 4]
        for _ in range(30):
            broker.infer({})

        assert rpc_started.wait(2)
        request = policy.infer.call_args.kwargs
        assert request["inference_delay"] == sent_delay
        prefix = request["prev_chunk_left_over"]
        np.testing.assert_array_equal(prefix[:, 0], np.arange(130, 150))
        executed = [broker.infer({})["actions"] for _ in range(consumed)]
        np.testing.assert_array_equal(executed, prefix[:consumed])
        old_queue, old_original_queue = queue.queue, queue.original_queue
        response_ready.set()

        if fail_fast and consumed > sent_delay:
            assert broker._stop_event.wait(2)
            with pytest.raises(RuntimeError, match="Actual delay of 12 exceeds the frozen prefix length of 9"):
                broker.infer({})
            assert not merged.is_set()
            assert queue.queue is old_queue
            assert queue.original_queue is old_original_queue
            assert queue.qsize() == 20 - consumed
        else:
            assert merged.wait(2)
            assert broker.infer({})["actions"][0] == 1000 + consumed

        if delay_cap is None:
            warning.assert_not_called()
        else:
            warning.assert_called_once()
            assert "max_inference_delay=9" in warning.call_args.args[0]
    finally:
        response_ready.set()
        broker.stop()


@pytest.mark.parametrize("cap", [-1, 3, True, 9.5])
def test_delay_cap_must_cover_warmup_delay(cap):
    with pytest.raises(ValueError, match="max_inference_delay"):
        RTCActionChunkBroker(Mock(), default_delay=4, max_inference_delay=cap)


@pytest.mark.parametrize(("entrypoint", "results"), [("warmup", []), ("infer", [action_chunk()])])
def test_fail_fast_reports_original_warmup_error_without_retries(entrypoint, results):
    error = ValueError("synthetic chunk validation failure")
    policy = Mock(infer=Mock(side_effect=[*results, error]))
    broker = RTCActionChunkBroker(policy, fail_fast=True)
    try:
        with pytest.raises(ValueError, match="synthetic chunk validation failure") as failure:
            getattr(broker, entrypoint)({})
        assert failure.value is error
        assert broker._action_queue.empty()
    finally:
        broker.stop()
    assert policy.infer.call_count == len(results) + 1


def test_fail_fast_reports_runtime_error_with_actions_still_buffered():
    error = TimeoutError("synthetic transport failure")
    policy = Mock(infer=Mock(side_effect=[action_chunk(), action_chunk(), error]))
    broker = RTCActionChunkBroker(policy, fail_fast=True)
    try:
        broker.warmup({})
        for _ in range(30):
            broker.infer({})
        assert broker._stop_event.wait(2)
        with pytest.raises(TimeoutError, match="synthetic transport failure") as failure:
            broker.infer({})
        assert failure.value is error
        assert broker._action_queue.qsize() == 20
    finally:
        broker.stop()
    assert policy.infer.call_count == 3


@pytest.mark.parametrize(("result", "message"), [({}, "no 'actions' key"), ({"actions": np.empty((0, 58))}, "empty")])
def test_fail_fast_reports_missing_or_empty_actions(result, message):
    policy = Mock(infer=Mock(return_value=result))
    broker = RTCActionChunkBroker(policy, fail_fast=True)
    try:
        with pytest.raises(RuntimeError, match=message):
            broker.warmup({})
    finally:
        broker.stop()
    policy.infer.assert_called_once()


def test_fail_fast_empty_queue_never_sends_empty_prefix_or_enqueues_late_reply():
    rpc_started = threading.Event()
    response_ready = threading.Event()

    def infer(obs, **kwargs):
        if policy.infer.call_count < 3:
            return warmup_reply(obs, **kwargs)
        rpc_started.set()
        assert response_ready.wait(2)
        return action_chunk(1000)

    policy = Mock(infer=Mock(side_effect=infer))
    broker = RTCActionChunkBroker(policy, fail_fast=True)
    try:
        broker.warmup({})
        for _ in range(30):
            broker.infer({})
        assert rpc_started.wait(2)
        for _ in range(20):
            broker.infer({})
        # The request stays blocked until after the failed pop.
        with pytest.raises(RuntimeError, match="Action queue is empty"):
            broker.infer({})
        assert not response_ready.is_set()
    finally:
        response_ready.set()
        broker.stop()
    assert policy.infer.call_count == 3
    assert policy.infer.call_args.kwargs["prev_chunk_left_over"].shape == (20, 58)
    assert broker._action_queue.empty()


def test_fail_fast_stop_unblocks_waiter_and_times_out_on_in_flight_request(monkeypatch):
    monkeypatch.setattr(rtc_action_chunk_broker, "_FAIL_FAST_STOP_TIMEOUT_S", 0.05)
    phase2_entered = threading.Event()
    response_ready = threading.Event()

    def infer(obs, **kwargs):
        if policy.infer.call_count == 2:
            phase2_entered.set()
            assert response_ready.wait(2)
        return warmup_reply(obs, **kwargs)

    policy = Mock(infer=Mock(side_effect=infer))
    broker = RTCActionChunkBroker(policy, fail_fast=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            warmup = pool.submit(broker.warmup, {})
            assert phase2_entered.wait(2)
            with pytest.raises(TimeoutError, match="Do not reuse"):
                broker.stop()
            with pytest.raises(RuntimeError, match="has stopped"):
                warmup.result(timeout=1)
            with pytest.raises(RuntimeError, match="has stopped"):
                broker.reset()
            with pytest.raises(RuntimeError, match="has stopped"):
                broker.infer({})
        finally:
            response_ready.set()
            broker.stop()
    assert policy.infer.call_count == 2
    assert broker._action_queue.empty()


def test_default_mode_retries_after_warmup_error():
    policy = Mock(infer=Mock(side_effect=[TimeoutError("synthetic failure"), action_chunk(), action_chunk(100)]))
    broker = RTCActionChunkBroker(policy)
    try:
        broker.warmup({})
        assert broker.infer({})["actions"][0] == 100
        assert policy.infer.call_count == 3
    finally:
        broker.stop()
