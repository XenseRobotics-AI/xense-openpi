import dataclasses

import numpy as np
import pytest

from openpi.training import config as _config
from openpi.training import registry
import openpi.transforms as transforms


@pytest.mark.parametrize("use_delta", [True, False])
def test_rebot_b601_dataset_pipeline_roundtrip(monkeypatch, tmp_path, use_delta):
    monkeypatch.setattr(_config.ModelTransformFactory, "__call__", lambda self, model: transforms.Group())
    factory = dataclasses.replace(
        _config.LeRobotRebotB601DataConfig(repo_id="Xense/grass_lift_1208"),
        use_delta_cartesian_actions=use_delta,
    )
    model = _config.pi0_config.Pi0Config(pi05=True)
    data_config = factory.create(tmp_path, model)

    assert registry.resolve(registry.all_registries()["DATA_CONFIGS"], "LeRobotRebotB601DataConfig") is type(factory)
    assert data_config.action_sequence_keys == ("action",)
    state = np.arange(10, dtype=np.float32)
    actions = np.stack([state + 1, state + 2])
    sample = {
        "observation.state": state,
        "action": actions.copy(),
        "task": "grass_lift_1208",
        "observation.images.head": np.full((3, 8, 8), 1, dtype=np.uint8),
        "observation.images.left_wrist": np.full((3, 8, 8), 2, dtype=np.uint8),
    }
    result = transforms.compose([*data_config.repack_transforms.inputs, *data_config.data_transforms.inputs])(sample)

    np.testing.assert_array_equal(result["image"]["base_0_rgb"], np.full((8, 8, 3), 1, dtype=np.uint8))
    np.testing.assert_array_equal(result["image"]["right_wrist_0_rgb"], np.full((8, 8, 3), 2, dtype=np.uint8))
    np.testing.assert_array_equal(result["image"]["left_wrist_0_rgb"], np.zeros((8, 8, 3), dtype=np.uint8))
    assert result["image_mask"] == {
        "base_0_rgb": np.True_,
        "left_wrist_0_rgb": np.False_,
        "right_wrist_0_rgb": np.True_,
    }
    assert result["prompt"] == sample["task"]
    np.testing.assert_array_equal(result["state"], state)
    expected = actions.copy()
    if use_delta:
        expected[:, :9] -= state[:9]
    np.testing.assert_array_equal(result["actions"], expected)

    result["actions"] = np.pad(result["actions"], ((0, 0), (0, model.action_dim - 10)))
    restored = transforms.compose(data_config.data_transforms.outputs)(result)
    np.testing.assert_allclose(restored["actions"], actions)


def test_rebot_b601_rt_camera_names(monkeypatch, tmp_path):
    monkeypatch.setattr(_config.ModelTransformFactory, "__call__", lambda self, model: transforms.Group())
    model = _config.pi0_config.Pi0Config(pi05=True)
    factory = _config.LeRobotRebotB601DataConfig(repo_id="Xense/grass_lift_1208")
    # Serving bypasses the dataset repack step, including for RTC prefixes.
    preprocess = transforms.compose(factory.create(tmp_path, model).data_transforms.inputs)
    head = np.full((3, 8, 8), 1, dtype=np.uint8)
    wrist = np.full((3, 8, 8), 2, dtype=np.uint8)
    obs = {"images": {"head": head, "right_wrist": wrist}, "state": np.zeros(10, dtype=np.float32)}
    result = preprocess(obs)
    np.testing.assert_array_equal(result["image"]["base_0_rgb"], head.transpose(1, 2, 0))
    np.testing.assert_array_equal(result["image"]["right_wrist_0_rgb"], wrist.transpose(1, 2, 0))
    assert result["image_mask"]["right_wrist_0_rgb"]
    assert not result["image_mask"]["left_wrist_0_rgb"]
    assert set(obs["images"]) == {"head", "right_wrist"}

    with pytest.raises(ValueError, match="both wrist and right_wrist"):
        preprocess({**obs, "images": {**obs["images"], "wrist": wrist}})
    with pytest.raises(ValueError, match="Unexpected cameras"):
        preprocess({**obs, "images": {**obs["images"], "extra": wrist}})
    nova = _config.LeRobotDobotNova5DataConfig(repo_id="test/nova")
    with pytest.raises(ValueError, match="Unexpected cameras"):
        transforms.compose(nova.create(tmp_path, model).data_transforms.inputs)(obs)
