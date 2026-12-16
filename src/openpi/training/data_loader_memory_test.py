import dataclasses
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from openpi.models import model as _model
from openpi.models import tokenizer
from openpi.training import config
from openpi.training import data_loader
import openpi.transforms as transforms

_EXPERIMENT = "pi05_memory_bi_rebot_cup_ball_tracking_1028_h100"
_HEAD = "observation.images.head"
_LEFT = "observation.images.left_left_wrist"
_RIGHT = "observation.images.right_right_wrist"
_STATE = "observation.state"
_RGB_KEYS = (_HEAD, _LEFT, _RIGHT)
_TACTILE_KEY = "observation.images.left_left_tactile_left"
_UNUSED_KEY = "observation.images.unused"
_FPS = 30
# Without jitter only the units themselves are requested; with jitter the window reaches back far
# enough that every drawn offset lands inside it.
_WINDOW = [-10, -5, 0]
_MEMORY = [-190 + 5 * index for index in range(36)]
_JITTER_WINDOW = list(range(-14, 1))
_JITTER_MEMORY = [-194 + 5 * index for index in range(36)]
_EPISODE_LENGTH = 200


@pytest.fixture
def fake_lerobot(monkeypatch):
    """LeRobot stand-in that clamps and flags out-of-episode frames the way the real reader does."""
    metadata = SimpleNamespace(
        fps=_FPS,
        tasks={0: "Track the cup"},
        video_keys=(*_RGB_KEYS, _TACTILE_KEY, _UNUSED_KEY),
        features={key: {} for key in (*_RGB_KEYS, _STATE)},
    )
    monkeypatch.setattr(data_loader.lerobot_dataset, "LeRobotDatasetMetadata", lambda *args, **kwargs: metadata)
    instances = []

    class Dataset:
        def __init__(self, repo_id, *, delta_timestamps, **kwargs):
            self.delta_timestamps = delta_timestamps
            instances.append(self)

        def __len__(self):
            return 2 * _EPISODE_LENGTH

        def __getitem__(self, index):
            episode_start = (index // _EPISODE_LENGTH) * _EPISODE_LENGTH
            episode_end = episode_start + _EPISODE_LENGTH
            item = {"task": metadata.tasks[0], "task_index": 0}
            for key, timestamps in self.delta_timestamps.items():
                deltas = [round(timestamp * _FPS) for timestamp in timestamps]
                frames = [min(max(index + delta, episode_start), episode_end - 1) for delta in deltas]
                item[f"{key}_is_pad"] = torch.tensor(
                    [(index + delta < episode_start) or (index + delta >= episode_end) for delta in deltas]
                )
                if key == "action":
                    item[key] = torch.full((len(deltas), 20), 100.0)
                elif key == _STATE:
                    item[key] = torch.tensor(frames, dtype=torch.float32)[:, None].repeat(1, 20)
                else:
                    # One uniform uint8 frame per absolute index, so a selected frame names its source.
                    item[key] = torch.tensor([frame % 256 for frame in frames], dtype=torch.uint8)[
                        :, None, None, None
                    ].repeat(1, 3, 12, 16)
            for key in self.decode_video_keys:
                if key not in item:
                    item[key] = torch.zeros((3, 12, 16), dtype=torch.float32)
            if _STATE not in item:
                item[_STATE] = torch.full((20,), float(index))
            return item

    monkeypatch.setattr(data_loader, "SelectiveVideoLeRobotDataset", Dataset)
    return instances


@pytest.fixture
def fake_tokenizer(monkeypatch):
    """Tokenizer stand-in that encodes the first state dim at the length the model asks for."""

    def make_tokenizer(max_len=48):
        tokenizer_mock = mock.Mock()
        tokenizer_mock.tokenize.side_effect = lambda prompt, state: (
            np.full(max_len, int(state[0]), dtype=np.int32),
            np.ones(max_len, dtype=np.bool_),
        )
        return tokenizer_mock

    monkeypatch.setattr(tokenizer, "PaligemmaTokenizer", make_tokenizer)
    return make_tokenizer


def _memory_config(tmp_path, model=None):
    experiment = config.get_config(_EXPERIMENT)
    model = model or experiment.model
    return experiment, model, experiment.data.create(tmp_path, model)


def test_memory_experiment_requests_state_and_sparse_head_history(tmp_path, fake_lerobot):
    _, model, data_config = _memory_config(tmp_path)

    assert model.hist_horizon == 3
    assert model.memory_history == 36
    assert data_config.hist_interval == 5
    assert not data_config.enable_jitter
    assert data_config.prompt_from_task
    assert not data_config.tactile

    data_loader.create_torch_dataset(data_config, model.action_horizon, model)

    (lerobot,) = fake_lerobot
    assert lerobot.decode_video_keys == frozenset(_RGB_KEYS)
    assert lerobot.delta_timestamps == {
        "action": [index / _FPS for index in range(model.action_horizon)],
        # Head-only memory frames in front of the three units, never a dense history decode.
        _HEAD: [index / _FPS for index in _MEMORY + _WINDOW],
        _LEFT: [index / _FPS for index in _WINDOW],
        _RIGHT: [index / _FPS for index in _WINDOW],
        _STATE: [index / _FPS for index in _WINDOW],
    }


def test_memory_sample_is_aligned_across_views_and_state(tmp_path, fake_lerobot):
    _, model, data_config = _memory_config(tmp_path)
    raw = data_loader.create_torch_dataset(data_config, model.action_horizon, model)

    sample = raw[390]

    assert sample["prompt"] == "Track the cup"
    for key in _RGB_KEYS:
        np.testing.assert_array_equal(sample[key][:, 0, 0, 0], np.asarray([380, 385, 390]) % 256)
    np.testing.assert_array_equal(sample[_STATE][:, 0], [380, 385, 390])
    np.testing.assert_array_equal(sample[transforms.HISTORY_MASK_KEY], [True, True, True])
    # Oldest first, one frame every hist_interval, strictly before the window.
    np.testing.assert_array_equal(
        sample[transforms.MEMORY_HEAD_KEY][:, 0, 0, 0], np.asarray(list(range(200, 380, 5))) % 256
    )
    np.testing.assert_array_equal(sample[transforms.MEMORY_MASK_KEY], np.ones(36, dtype=bool))
    # The memory frames never enter the window.
    assert sample[_HEAD].shape[0] == 3


def test_memory_sample_masks_frames_padded_at_an_episode_start(tmp_path, fake_lerobot):
    _, model, data_config = _memory_config(tmp_path)
    raw = data_loader.create_torch_dataset(data_config, model.action_horizon, model)

    sample = raw[205]

    # Offset -10 reaches into the previous episode; LeRobot clamped it to this episode's first
    # frame, which is also the real frame of the -5 unit, so only the flag tells them apart.
    np.testing.assert_array_equal(sample[_HEAD][:, 0, 0, 0], np.asarray([200, 200, 205]) % 256)
    np.testing.assert_array_equal(sample[transforms.HISTORY_MASK_KEY], [False, True, True])
    np.testing.assert_array_equal(sample[transforms.MEMORY_HEAD_KEY][:, 0, 0, 0], np.full(36, 200) % 256)
    np.testing.assert_array_equal(sample[transforms.MEMORY_MASK_KEY], np.zeros(36, dtype=bool))


def test_jitter_max_negative_offset_keeps_views_state_and_mask_aligned(tmp_path, fake_lerobot, monkeypatch):
    _, model, data_config = _memory_config(tmp_path)
    monkeypatch.setattr(transforms.random, "choice", lambda choices: -2)
    raw = data_loader.create_torch_dataset(
        dataclasses.replace(data_config, enable_jitter=True), model.action_horizon, model
    )

    (lerobot,) = fake_lerobot
    assert lerobot.delta_timestamps[_HEAD] == [index / _FPS for index in _JITTER_MEMORY + _JITTER_WINDOW]
    assert lerobot.delta_timestamps[_STATE] == [index / _FPS for index in _JITTER_WINDOW]

    sample = raw[390]

    # Every gap draws -2, so the oldest unit sits at -14: the edge of the requested window. No
    # view is clipped into its first frame and none reaches into the memory frames.
    expected = np.asarray([376, 383, 390]) % 256
    for key in _RGB_KEYS:
        np.testing.assert_array_equal(sample[key][:, 0, 0, 0], expected)
    np.testing.assert_array_equal(sample[_STATE][:, 0], [376, 383, 390])
    np.testing.assert_array_equal(sample[transforms.HISTORY_MASK_KEY], [True, True, True])
    # The memory starts further back than the window, so its oldest frame reaches into the
    # previous episode: clamped to this episode's first frame and masked out.
    expected_memory = np.asarray(list(range(196, 376, 5)))
    expected_memory[0] = 200
    np.testing.assert_array_equal(sample[transforms.MEMORY_HEAD_KEY][:, 0, 0, 0], expected_memory % 256)
    np.testing.assert_array_equal(sample[transforms.MEMORY_MASK_KEY], [False] + [True] * 35)
    assert sample[_HEAD].shape[0] == 3
    assert sample[_LEFT].shape[0] == 3


def test_memory_batch_shapes_and_per_frame_tokens(tmp_path, fake_lerobot, fake_tokenizer):
    _, model, data_config = _memory_config(tmp_path)
    raw = data_loader.create_torch_dataset(data_config, model.action_horizon, model)
    dataset = data_loader.transform_dataset(raw, data_config, skip_norm_stats=True)

    sample = dataset[390]

    # One prompt per unit, each carrying its own frame's state; only the newest state is left.
    assert sample["tokenized_prompt"].shape == (3, model.max_token_len)
    np.testing.assert_array_equal(sample["tokenized_prompt"][:, 0], [380, 385, 390])
    assert sample["state"].shape == (model.action_dim,)
    assert sample["state"][0] == 390
    # Deltas are taken against the newest state, and the gripper dims stay absolute.
    np.testing.assert_array_equal(sample["actions"][0, 0:9], 100 - 390)
    np.testing.assert_array_equal(sample["actions"][0, 9], 100)
    np.testing.assert_array_equal(sample["actions"][0, 10:19], 100 - 390)
    np.testing.assert_array_equal(sample["actions"][0, 19], 100)

    loader = data_loader.TorchDataLoader(dataset, local_batch_size=2, num_batches=1)
    try:
        batch = next(iter(loader))
    finally:
        loader.close()

    assert len(batch["image"]) == len(_RGB_KEYS)
    assert all(image.shape == (2, 3, 224, 224, 3) for image in batch["image"].values())
    assert batch[transforms.MEMORY_IMAGES_KEY].shape == (2, 36, 224, 224, 3)
    assert np.dtype(batch[transforms.MEMORY_IMAGES_KEY].dtype) == np.uint8
    assert batch[transforms.HISTORY_MASK_KEY].shape == (2, 3)
    assert batch[transforms.MEMORY_MASK_KEY].shape == (2, 36)
    assert batch["state"].shape == (2, model.action_dim)
    assert batch["tokenized_prompt"].shape == (2, 3, model.max_token_len)
    assert batch["tokenized_prompt_mask"].shape == (2, 3, model.max_token_len)
    assert batch["actions"].shape == (2, model.action_horizon, model.action_dim)

    # The batch has to satisfy the model's Observation contract, typecheck included.
    observation = _model.Observation.from_dict(batch)
    assert observation.images["base_0_rgb"].shape == (2, 3, 224, 224, 3)
    assert observation.tokenized_prompt.shape == (2, 3, model.max_token_len)
    assert observation.history_mask.shape == (2, 3)
    assert observation.memory_images.shape == (2, 36, 224, 224, 3)
    assert observation.memory_images.dtype == np.float32
    assert float(np.min(observation.memory_images)) >= -1.0
    assert float(np.max(observation.memory_images)) <= 1.0
    assert observation.memory_mask.shape == (2, 36)


def test_memory_sample_normalizes_state_and_actions_under_their_own_keys(tmp_path, fake_lerobot, fake_tokenizer):
    _, model, data_config = _memory_config(tmp_path)
    norm_stats = {
        "state": transforms.NormStats(mean=np.full(20, 10.0), std=np.full(20, 2.0)),
        "actions": transforms.NormStats(mean=np.zeros(20), std=np.ones(20)),
    }
    raw = data_loader.create_torch_dataset(data_config, model.action_horizon, model)
    dataset = data_loader.transform_dataset(
        raw, dataclasses.replace(data_config, norm_stats=norm_stats, use_quantile_norm=False)
    )

    sample = dataset[390]

    # Every unit's state is normalized under the same "state" key before it is tokenized, and
    # only the newest one is left for the model.
    normalized = [(index - 10) / (2 + 1e-6) for index in (380, 385, 390)]
    np.testing.assert_array_equal(sample["tokenized_prompt"][:, 0], [int(value) for value in normalized])
    np.testing.assert_allclose(sample["state"][0], normalized[-1], rtol=1e-6)
    # Deltas are taken against the raw newest state, then normalized.
    np.testing.assert_allclose(sample["actions"][0, 0], (100 - 390) / (1 + 1e-6), rtol=1e-6)
    # The memory frames are images: they are resized, not normalized.
    assert np.dtype(sample[transforms.MEMORY_IMAGES_KEY].dtype) == np.uint8


def test_single_frame_config_keeps_the_plain_dataset(tmp_path, fake_lerobot, fake_tokenizer):
    experiment, _, _ = _memory_config(tmp_path)
    model = dataclasses.replace(experiment.model, hist_horizon=1, memory_history=0)
    data_config = experiment.data.create(tmp_path, model)
    raw = data_loader.create_torch_dataset(data_config, model.action_horizon, model)

    (lerobot,) = fake_lerobot
    assert lerobot.delta_timestamps == {"action": [index / _FPS for index in range(model.action_horizon)]}

    dataset = data_loader.transform_dataset(raw, data_config, skip_norm_stats=True)
    sample = dataset[390]

    assert all(image.shape == (224, 224, 3) for image in sample["image"].values())
    assert sample["state"].shape == (model.action_dim,)
    assert sample["tokenized_prompt"].shape == (model.max_token_len,)
    assert transforms.MEMORY_IMAGES_KEY not in sample
    assert transforms.HISTORY_MASK_KEY not in sample
    assert transforms.MEMORY_MASK_KEY not in sample


def test_explicit_history_keys_override_decoded_video_default(fake_lerobot):
    data_config = config.DataConfig(repo_id="dummy/repo", action_sequence_keys=("action",), hist_sequence_keys=(_HEAD,))
    dataset = data_loader.create_torch_dataset(data_config, 2, SimpleNamespace(hist_horizon=3))

    (lerobot,) = fake_lerobot
    assert lerobot.delta_timestamps == {"action": [0, 1 / _FPS], _HEAD: [-2 / _FPS, -1 / _FPS, 0]}
    assert dataset[0][_HEAD].shape == (3, 3, 12, 16)
    assert dataset[0][_LEFT].shape == (3, 12, 16)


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


def test_memory_without_a_sliding_window_fails_before_creating_dataset(fake_lerobot):
    data_config = config.DataConfig(repo_id="dummy/repo")

    with pytest.raises(ValueError, match="memory_history needs hist_horizon > 1"):
        data_loader.create_torch_dataset(data_config, 2, SimpleNamespace(hist_horizon=1, memory_history=4))
    assert not fake_lerobot


def test_memory_without_a_head_repack_entry_fails(fake_lerobot):
    data_config = config.DataConfig(
        repo_id="dummy/repo",
        repack_transforms=transforms.Group(
            inputs=[transforms.RepackTransform({"images": {"top": _HEAD}, "state": _STATE})]
        ),
    )

    with pytest.raises(ValueError, match="images/head"):
        data_loader.create_torch_dataset(data_config, 2, SimpleNamespace(hist_horizon=3, memory_history=4))


def test_memory_head_must_be_a_history_key(fake_lerobot):
    data_config = config.DataConfig(
        repo_id="dummy/repo",
        hist_sequence_keys=(_LEFT,),
        repack_transforms=transforms.Group(
            inputs=[
                transforms.RepackTransform(
                    {"images": {"head": _HEAD, "left_wrist": _LEFT}, "state": _STATE, "actions": "action"}
                )
            ]
        ),
    )

    with pytest.raises(ValueError, match="needs the head stream"):
        data_loader.create_torch_dataset(data_config, 2, SimpleNamespace(hist_horizon=3, memory_history=4))
