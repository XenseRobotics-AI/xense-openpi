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
