from types import SimpleNamespace

import numpy as np
import pytest

from openpi import transforms
from openpi.policies import policy as policy_lib
from openpi.policies import policy_config

_EMPTY_MEMORY = {"memory_kv_cache": None, "memory_prefix_mask": None, "memory_unit_count": 0}


class _FakeModel:
    def __init__(self, hist_horizon=3, *, training_time_rtc=False):
        self.hist_horizon = hist_horizon
        self._enable_training_time_rtc = training_time_rtc
        self.calls = []
        self.reset_counts = []
        self.sampled_kwargs = []
        self.rtc_sampled_kwargs = []

    def reset_memory(self, memory):
        self.reset_counts.append(memory["memory_unit_count"])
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


@pytest.fixture(autouse=True)
def capture_sampler_calls(monkeypatch):
    # Keep the fake methods on the original Python object so the test can inspect calls.
    monkeypatch.setattr(policy_lib.nnx_utils, "module_jit", lambda fn: fn)


@pytest.fixture
def observation():
    return {"state": np.zeros(2, dtype=np.float32), "image": {}, "image_mask": {}}


def test_memory_resets_at_horizon_and_rebinds_after_every_request(observation):
    model = _FakeModel()
    policy = policy_lib.Policy(model)
    noise = np.zeros((3, 2), dtype=np.float32)

    for step, expected_count in enumerate((0, 1, 2, 0, 1)):
        result = policy.infer(observation, step=step, num_steps=4, noise=noise)
        current, next_memory, num_steps, batched_noise = model.calls[-1]
        assert current["memory_unit_count"] == expected_count
        if expected_count == 0:
            assert current == _EMPTY_MEMORY
        else:
            assert current["memory_kv_cache"] == f"cache-{expected_count}"
            assert current["memory_prefix_mask"] == f"mask-{expected_count}"
        assert policy._memory is next_memory
        assert num_steps == 4
        np.testing.assert_array_equal(batched_noise, noise[None])
        np.testing.assert_array_equal(result["actions"], np.full((3, 2), expected_count))

    assert model.reset_counts == [0, 3]
    assert not model.sampled_kwargs


def test_explicit_reset_off_horizon_boundary(observation):
    model = _FakeModel()
    policy = policy_lib.Policy(model)
    policy.infer(observation, step=0)
    policy.infer(observation, step=1, reset_memory=True)

    assert model.reset_counts == [0, 1]
    assert model.calls[-1][0] == _EMPTY_MEMORY


@pytest.mark.parametrize("kwargs", [{}, {"step": 1.5}, {"step": True}])
def test_memory_requires_integer_step(observation, kwargs):
    model = _FakeModel()
    policy = policy_lib.Policy(model)
    with pytest.raises(ValueError, match="requires an integer step"):
        policy.infer(observation, **kwargs)
    assert not model.calls
    assert not model.reset_counts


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
    assert not model.reset_counts


def test_recorder_forwards_memory_controls(observation, tmp_path):
    model = _FakeModel()
    recorder = policy_lib.PolicyRecorder(policy_lib.Policy(model), str(tmp_path))
    recorder.infer(observation, step=1, reset_memory=True)

    assert model.reset_counts == [0]
    assert len(model.calls) == 1
    assert (tmp_path / "step_0.npy").is_file()


@pytest.mark.parametrize(
    ("model_attrs", "data_attrs", "horizon", "interval"),
    [({"hist_horizon": 3}, {"hist_interval": 5}, 3, 5), ({}, {}, 1, 1)],
)
def test_trained_policy_serves_memory_metadata(monkeypatch, tmp_path, model_attrs, data_attrs, horizon, interval):
    monkeypatch.setattr(policy_config._model, "restore_params", lambda *args, **kwargs: {})
    model = _FakeModel(hist_horizon=horizon)
    data_config = SimpleNamespace(
        data_transforms=transforms.Group(), model_transforms=transforms.Group(), use_quantile_norm=False, **data_attrs
    )
    config = SimpleNamespace(
        model=SimpleNamespace(load=lambda params: model, **model_attrs),
        data=SimpleNamespace(create=lambda assets_dirs, model_config: data_config),
        assets_dirs=tmp_path,
        policy_metadata={"robot": "b601"},
    )

    policy = policy_config.create_trained_policy(config, tmp_path, norm_stats={})

    assert policy.metadata == {
        "robot": "b601",
        "memory": {"format": "streampi-v1", "hist_horizon": horizon, "hist_interval": interval},
    }
    assert config.policy_metadata == {"robot": "b601"}
