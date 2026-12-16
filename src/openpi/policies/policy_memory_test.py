import time
from types import SimpleNamespace

import numpy as np
import pytest

from openpi import transforms
from openpi.policies import policy as policy_lib
from openpi.policies import policy_config

_EMPTY_MEMORY = {"memory_kv_cache": None, "memory_prefix_mask": None, "memory_unit_count": 0}


class _FakeModel:
    def __init__(self, hist_horizon=3, *, training_time_rtc=False, with_init_memory=True):
        self.hist_horizon = hist_horizon
        self._enable_training_time_rtc = training_time_rtc
        self.calls = []
        self.init_batch_sizes = []
        self.sampled_kwargs = []
        self.rtc_sampled_kwargs = []
        if with_init_memory:
            self.init_memory = self._init_memory

    def _init_memory(self, batch_size):
        self.init_batch_sizes.append(batch_size)
        return dict(_EMPTY_MEMORY)

    def sample_actions_with_memory(self, rng, observation, memory, *, num_steps=10, noise=None):
        count = memory["memory_unit_count"]
        assert observation.state.shape == (1, 2)
        next_memory = {
            "memory_kv_cache": f"cache-{count + 1}",
            "memory_prefix_mask": f"mask-{count + 1}",
            "memory_unit_count": count + 1,
        }
        self.calls.append((dict(memory), next_memory, num_steps, noise))
        return np.full((1, 3, 2), count, dtype=np.float32), next_memory

    def sample_actions(self, rng, observation, **kwargs):
        self.sampled_kwargs.append(kwargs)
        return np.zeros((1, 3, 2), dtype=np.float32)

    def training_time_rtc_sample_actions(self, rng, observation, **kwargs):
        self.rtc_sampled_kwargs.append(kwargs)
        return np.zeros((1, 3, 2), dtype=np.float32)


class _HostCopy:
    """Array-like whose host copy blocks, like a JAX dispatch that has not landed yet."""

    def __init__(self, value, delay):
        self._value = value
        self._delay = delay

    def __array__(self, dtype=None):
        time.sleep(self._delay)
        return np.asarray(self._value, dtype=dtype)


class _SlowActions:
    def __init__(self, value, delay):
        self._value = value
        self._delay = delay

    def __getitem__(self, index):
        return _HostCopy(self._value[index], self._delay)


@pytest.fixture(autouse=True)
def capture_sampler_calls(monkeypatch):
    # Keep the fake methods on the original Python object so the test can inspect calls.
    monkeypatch.setattr(policy_lib.nnx_utils, "module_jit", lambda fn: fn)


@pytest.fixture
def observation():
    return {"state": np.zeros(2, dtype=np.float32), "image": {}, "image_mask": {}}


def test_memory_extends_across_windows_without_periodic_reset(observation):
    model = _FakeModel(hist_horizon=3)
    policy = policy_lib.Policy(model)
    noise = np.zeros((3, 2), dtype=np.float32)

    # Seven steps span more than two sliding windows: memory must never be dropped.
    for step in range(7):
        result = policy.infer(observation, step=step, num_steps=4, noise=noise)
        current, next_memory, num_steps, batched_noise = model.calls[-1]
        assert current["memory_unit_count"] == step
        if step == 0:
            assert current == _EMPTY_MEMORY
        else:
            assert current["memory_kv_cache"] == f"cache-{step}"
            assert current["memory_prefix_mask"] == f"mask-{step}"
        assert policy._memory is next_memory
        assert num_steps == 4
        np.testing.assert_array_equal(batched_noise, noise[None])
        np.testing.assert_array_equal(result["actions"], np.full((3, 2), step))

    assert model.init_batch_sizes == [1]
    assert not model.sampled_kwargs


def test_failed_prediction_can_retry_the_same_step(observation, monkeypatch):
    policy = policy_lib.Policy(_FakeModel())
    policy.infer(observation, step=0)

    def fail(_outputs):
        raise RuntimeError("output transform failed")

    with monkeypatch.context() as patch:
        patch.setattr(policy, "_output_transform", fail)
        with pytest.raises(RuntimeError, match="output transform failed"):
            policy.infer(observation, step=1)
    np.testing.assert_array_equal(policy.infer(observation, step=1)["actions"], np.ones((3, 2)))


def test_explicit_reset_rebuilds_memory_off_window_boundary(observation):
    model = _FakeModel()
    policy = policy_lib.Policy(model)
    policy.infer(observation, step=0)
    policy.infer(observation, step=1, reset_memory=True)

    assert model.init_batch_sizes == [1, 1]
    assert model.calls[-1][0] == _EMPTY_MEMORY

    # Step numbering keeps counting from the reset request.
    policy.infer(observation, step=2)
    assert model.calls[-1][0]["memory_unit_count"] == 1


def test_step_zero_restarts_the_episode(observation):
    model = _FakeModel()
    policy = policy_lib.Policy(model)
    policy.infer(observation, step=0)
    policy.infer(observation, step=1)
    policy.infer(observation, step=0)

    assert model.init_batch_sizes == [1, 1]
    assert model.calls[-1][0] == _EMPTY_MEMORY


@pytest.mark.parametrize("step", [1, 3, 5, 0])
def test_rejects_broken_step_sequence(observation, step):
    model = _FakeModel()
    policy = policy_lib.Policy(model)
    policy.infer(observation, step=0)
    policy.infer(observation, step=1)

    if step == 0:
        # Step 0 opens a new episode instead of continuing the running one.
        policy.infer(observation, step=step)
        assert model.init_batch_sizes == [1, 1]
        return

    with pytest.raises(ValueError, match="consecutive steps"):
        policy.infer(observation, step=step)
    assert len(model.calls) == 2
    assert model.init_batch_sizes == [1]

    # A rejected request must leave the episode usable.
    policy.infer(observation, step=2)
    assert model.calls[-1][0]["memory_unit_count"] == 2


def test_first_request_must_start_an_episode(observation):
    model = _FakeModel()
    policy = policy_lib.Policy(model)

    with pytest.raises(ValueError, match="start an episode"):
        policy.infer(observation, step=4)
    assert not model.calls
    assert not model.init_batch_sizes


def test_reset_memory_state_forces_a_new_episode(observation):
    model = _FakeModel()
    policy = policy_lib.Policy(model)
    policy.infer(observation, step=0)
    policy.infer(observation, step=1)

    policy.reset_memory_state()

    with pytest.raises(ValueError, match="start an episode"):
        policy.infer(observation, step=2)
    policy.infer(observation, step=0)
    assert model.init_batch_sizes == [1, 1]
    assert model.calls[-1][0] == _EMPTY_MEMORY


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({}, "requires an integer step"),
        ({"step": 1.5}, "requires an integer step"),
        ({"step": True}, "requires an integer step"),
        ({"step": "0"}, "requires an integer step"),
        ({"step": -1}, "non-negative step"),
    ],
)
def test_memory_requires_integer_step(observation, kwargs, error):
    model = _FakeModel()
    policy = policy_lib.Policy(model)
    with pytest.raises(ValueError, match=error):
        policy.infer(observation, **kwargs)
    assert not model.calls
    assert not model.init_batch_sizes


def test_memory_requires_boolean_reset(observation):
    model = _FakeModel()
    policy = policy_lib.Policy(model)
    with pytest.raises(ValueError, match="reset_memory must be a boolean"):
        policy.infer(observation, step=0, reset_memory=1)
    assert not model.calls


def test_memory_requires_model_init_memory(observation):
    with pytest.raises(ValueError, match="init_memory"):
        policy_lib.Policy(_FakeModel(with_init_memory=False))


def test_policy_timing_waits_for_actions(observation):
    model = _FakeModel()
    model.sample_actions_with_memory = lambda rng, obs, memory, **kwargs: (
        _SlowActions(np.zeros((1, 3, 2), dtype=np.float32), 0.05),
        memory,
    )
    policy = policy_lib.Policy(model)

    result = policy.infer(observation, step=0)

    np.testing.assert_array_equal(result["actions"], np.zeros((3, 2), dtype=np.float32))
    assert result["policy_timing"]["infer_ms"] >= 40


@pytest.mark.parametrize("training_time_rtc", [False, True])
def test_single_unit_ignores_memory_controls(observation, training_time_rtc):
    model = _FakeModel(hist_horizon=1, training_time_rtc=training_time_rtc)
    policy = policy_lib.Policy(model)
    policy.infer(observation)
    prefix = np.ones((2, 2), dtype=np.float32)
    policy.infer(observation, step=0, reset_memory=True, prev_chunk_left_over=prefix, inference_delay=2)

    calls = model.rtc_sampled_kwargs if training_time_rtc else model.sampled_kwargs
    assert calls[0] == {}
    assert set(calls[1]) == {"prev_chunk_left_over", "inference_delay"}
    np.testing.assert_array_equal(calls[1]["prev_chunk_left_over"], prefix[None])
    assert calls[1]["inference_delay"] == 2
    assert not model.calls
    assert not model.init_batch_sizes


def test_recorder_forwards_memory_controls(observation, tmp_path):
    model = _FakeModel()
    recorder = policy_lib.PolicyRecorder(policy_lib.Policy(model), str(tmp_path))
    recorder.infer(observation, step=1, reset_memory=True)

    assert model.init_batch_sizes == [1]
    assert len(model.calls) == 1
    assert (tmp_path / "step_0.npy").is_file()

    recorder.reset_memory_state()
    with pytest.raises(ValueError, match="start an episode"):
        recorder.infer(observation, step=2)


def _config(tmp_path, model_attrs, data_attrs):
    model = _FakeModel(hist_horizon=model_attrs.get("hist_horizon", 1))
    data_config = SimpleNamespace(
        data_transforms=transforms.Group(), model_transforms=transforms.Group(), use_quantile_norm=False, **data_attrs
    )
    return SimpleNamespace(
        model=SimpleNamespace(load=lambda params: model, **model_attrs),
        data=SimpleNamespace(create=lambda assets_dirs, model_config: data_config),
        assets_dirs=tmp_path,
        policy_metadata={"robot": "b601"},
    )


@pytest.mark.parametrize(
    ("model_attrs", "data_attrs", "horizon", "interval", "memory_history"),
    [
        ({"hist_horizon": 3}, {"hist_interval": 5}, 3, 5, 0),
        ({"hist_horizon": 3, "memory_history": 36}, {"hist_interval": 5}, 3, 5, 36),
        ({}, {}, 1, 1, 0),
    ],
)
def test_trained_policy_serves_memory_metadata(
    monkeypatch, tmp_path, model_attrs, data_attrs, horizon, interval, memory_history
):
    params = {"target_memory": {"gate": np.zeros(1)}} if memory_history else {}
    monkeypatch.setattr(policy_config._model, "restore_params", lambda *args, **kwargs: params)
    config = _config(tmp_path, model_attrs, data_attrs)

    policy = policy_config.create_trained_policy(config, tmp_path, norm_stats={})

    assert policy.metadata == {
        "robot": "b601",
        "memory": {
            "format": "sliding-v2",
            "hist_horizon": horizon,
            "hist_interval": interval,
            "memory_history": memory_history,
        },
    }
    assert config.policy_metadata == {"robot": "b601"}


def test_rejects_checkpoint_missing_target_memory(monkeypatch, tmp_path):
    monkeypatch.setattr(policy_config._model, "restore_params", lambda *args, **kwargs: {})
    config = _config(tmp_path, {"hist_horizon": 3, "memory_history": 36}, {"hist_interval": 5})

    with pytest.raises(ValueError, match="no target_memory"):
        policy_config.create_trained_policy(config, tmp_path, norm_stats={})


@pytest.mark.parametrize("horizon", [1, 3])
def test_rejects_checkpoint_with_unexpected_target_memory(monkeypatch, tmp_path, horizon):
    monkeypatch.setattr(
        policy_config._model, "restore_params", lambda *args, **kwargs: {"target_memory": {"gate": np.zeros(1)}}
    )
    config = _config(tmp_path, {"hist_horizon": horizon}, {"hist_interval": 5})

    with pytest.raises(ValueError, match="silently drop"):
        policy_config.create_trained_policy(config, tmp_path, norm_stats={})
