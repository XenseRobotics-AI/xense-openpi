import dataclasses
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from openpi.models import tokenizer
from openpi.training import config
from openpi.training import data_loader

_EXPERIMENT = "pi05_stream3_bi_rebot_cup_ball_tracking_1028_h100"
_HEAD = "observation.images.head"
_RGB_KEYS = (_HEAD, "observation.images.left_left_wrist", "observation.images.right_right_wrist")
_TACTILE_KEY = "observation.images.left_left_tactile_left"
_UNUSED_KEY = "observation.images.unused"
_FPS = 30


@pytest.fixture
def fake_lerobot(monkeypatch):
    metadata = SimpleNamespace(fps=_FPS, tasks={0: "Track the cup"}, video_keys=(*_RGB_KEYS, _TACTILE_KEY, _UNUSED_KEY))
    monkeypatch.setattr(data_loader.lerobot_dataset, "LeRobotDatasetMetadata", lambda *args, **kwargs: metadata)
    instances = []

    class Dataset:
        def __init__(self, repo_id, *, delta_timestamps, **kwargs):
            self.delta_timestamps = delta_timestamps
            instances.append(self)

        def __len__(self):
            return 4

        def __getitem__(self, index):
            item = {
                "action": np.zeros((len(self.delta_timestamps["action"]), 20), dtype=np.float32),
                "observation.state": np.zeros(20, dtype=np.float32),
                "task": metadata.tasks[0],
                "task_index": 0,
            }
            for key in self.decode_video_keys:
                timestamps = self.delta_timestamps.get(key)
                shape = (3, 12, 16) if timestamps is None else (len(timestamps), 3, 12, 16)
                item[key] = torch.zeros(shape, dtype=torch.float32)
            return item

    monkeypatch.setattr(data_loader, "SelectiveVideoLeRobotDataset", Dataset)
    return instances


@pytest.mark.parametrize("hist_horizon", [1, 3])
def test_rebot_config_batch_shape_and_timestamps(monkeypatch, tmp_path, fake_lerobot, hist_horizon):
    monkeypatch.delenv(config.DATASET_ROOT_ENV, raising=False)
    fake_tokenizer = mock.Mock()
    fake_tokenizer.tokenize.return_value = (np.zeros(200, dtype=np.int32), np.ones(200, dtype=np.bool_))
    monkeypatch.setattr(tokenizer, "PaligemmaTokenizer", mock.Mock(return_value=fake_tokenizer))
    experiment = config.get_config(_EXPERIMENT)
    assert experiment.model.hist_horizon == 3
    model = dataclasses.replace(experiment.model, hist_horizon=hist_horizon)
    data_config = experiment.data.create(tmp_path, model)

    assert data_config.hist_interval == 5
    assert data_config.enable_jitter
    assert data_config.prompt_from_task
    assert not data_config.tactile
    assert data_config.dataset_root is None
    raw = data_loader.create_torch_dataset(data_config, model.action_horizon, model)
    assert raw[0]["prompt"] == "Track the cup"

    dataset = data_loader.transform_dataset(raw, data_config, skip_norm_stats=True)
    loader = data_loader.TorchDataLoader(dataset, local_batch_size=2, num_batches=1)
    try:
        batch = next(iter(loader))
    finally:
        loader.close()

    history_shape = (3,) if hist_horizon > 1 else ()
    assert len(batch["image"]) == len(_RGB_KEYS)
    assert all(image.shape == (2, *history_shape, 224, 224, 3) for image in batch["image"].values())
    assert batch["actions"].shape == (2, model.action_horizon, model.action_dim)

    (lerobot,) = fake_lerobot
    assert lerobot.decode_video_keys == frozenset(_RGB_KEYS)
    expected_timestamps = {"action": [i / _FPS for i in range(model.action_horizon)]}
    if hist_horizon > 1:
        expected_timestamps.update({key: [i / _FPS for i in range(-10, 1)] for key in _RGB_KEYS})
    assert lerobot.delta_timestamps == expected_timestamps


def test_explicit_history_keys_override_decoded_video_default(fake_lerobot):
    data_config = config.DataConfig(repo_id="dummy/repo", action_sequence_keys=("action",), hist_sequence_keys=(_HEAD,))
    dataset = data_loader.create_torch_dataset(data_config, 2, SimpleNamespace(hist_horizon=3))

    (lerobot,) = fake_lerobot
    assert lerobot.delta_timestamps == {"action": [0, 1 / _FPS], _HEAD: [-2 / _FPS, -1 / _FPS, 0]}
    assert dataset[0][_HEAD].shape == (3, 3, 12, 16)
    assert dataset[0][_RGB_KEYS[1]].shape == (3, 12, 16)


def test_model_without_history_field_keeps_unwrapped_dataset(fake_lerobot):
    data_config = config.DataConfig(repo_id="dummy/repo", action_sequence_keys=("action",))
    dataset = data_loader.create_torch_dataset(data_config, 2, SimpleNamespace())

    assert dataset is fake_lerobot[0]
    assert dataset.delta_timestamps == {"action": [0, 1 / _FPS]}


def test_history_with_tactile_enabled_fails_before_creating_dataset(fake_lerobot):
    data_config = config.DataConfig(repo_id="dummy/repo", tactile=True)

    with pytest.raises(ValueError, match="Image history does not support tactile streams"):
        data_loader.create_torch_dataset(data_config, 2, SimpleNamespace(hist_horizon=3))
    assert not fake_lerobot
