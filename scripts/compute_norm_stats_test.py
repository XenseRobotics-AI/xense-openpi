"""The parquet norm-stats path must see exactly what the training dataset sees."""

import dataclasses
import pathlib

import numpy as np
import pytest

from openpi.models import pi0_config
from openpi.policies import xtac_umi_frame_relative_policy
from openpi.policies import xtac_umi_policy
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader
import openpi.transforms as transforms

from . import compute_norm_stats

_FPS = 30
_DIM = 4
_HORIZON = 3
_EPISODE_LENGTHS = (4, 3)
_FIRST_ROWS = np.cumsum((0, *_EPISODE_LENGTHS[:-1])).tolist()


def _dataset_root(tmp_path: pathlib.Path) -> pathlib.Path:
    # LeRobotDataset.create refuses to write into a directory that already exists.
    return tmp_path / "dataset"


def _write_dataset(root: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    """A parquet-only LeRobot dataset (no video) holding one episode per _EPISODE_LENGTHS entry."""
    import lerobot.datasets.lerobot_dataset as lerobot_dataset

    features = {
        name: {"dtype": "float32", "shape": (_DIM,), "names": [f"{name}[{i}]" for i in range(_DIM)]}
        for name in ("observation.state", "action")
    }
    dataset = lerobot_dataset.LeRobotDataset.create(
        repo_id="test/anchored", fps=_FPS, features=features, root=root, use_videos=False
    )
    states, actions = [], []
    for episode, length in enumerate(_EPISODE_LENGTHS):
        for frame in range(length):
            state = np.arange(_DIM, dtype=np.float32) + 10 * episode + frame
            action = state + 100
            dataset.add_frame({"observation.state": state, "action": action, "task": "pick"})
            states.append(state)
            actions.append(action)
        dataset.save_episode()
    dataset.finalize()
    return np.stack(states), np.stack(actions)


def _data_config(root: pathlib.Path, *, state_anchor: str = "previous_frame", **overrides) -> _config.DataConfig:
    return dataclasses.replace(
        _config.DataConfig(
            repo_id="test/anchored",
            dataset_root=str(root),
            repack_transforms=transforms.Group(
                inputs=[transforms.RepackTransform({"state": "observation.state", "actions": "action"})]
            ),
            action_sequence_keys=("action",),
            previous_state_keys=("observation.state",),
            state_anchor=state_anchor,
        ),
        **overrides,
    )


def _episode_first_row(row: int) -> int:
    return max(first for first in _FIRST_ROWS if first <= row)


def _expected_anchor_row(row: int, state_anchor: str) -> int:
    # episode_start: the episode's own first frame. previous_frame: the frame before, clamped
    # at the episode start -- which is what LeRobot does with a -1/fps delta timestamp.
    if state_anchor == "episode_start":
        return _episode_first_row(row)
    return max(row - 1, _episode_first_row(row))


@pytest.mark.parametrize("state_anchor", ["previous_frame", "episode_start"])
def test_parquet_stats_see_the_same_state_pairs_as_training(tmp_path: pathlib.Path, state_anchor: str):
    root = _dataset_root(tmp_path)
    data_config = _data_config(root, state_anchor=state_anchor)
    states, _ = _write_dataset(root)

    loader, _ = compute_norm_stats.create_parquet_dataloader(data_config, _HORIZON, batch_size=1000, dataset_root=root)
    (batch,) = list(loader)

    dataset = _data_loader.create_torch_dataset(data_config, _HORIZON, pi0_config.Pi0Config())
    training_states = np.stack([np.asarray(dataset[i]["observation.state"]) for i in range(len(dataset))])
    training_actions = np.stack([np.asarray(dataset[i]["action"]) for i in range(len(dataset))])

    assert batch["state"].shape == (len(states), 2, _DIM)
    np.testing.assert_allclose(batch["state"], training_states)
    np.testing.assert_allclose(batch["actions"], training_actions)

    # The anchor never crosses an episode boundary, whichever anchor the config asks for.
    expected_anchor = np.stack([states[_expected_anchor_row(row, state_anchor)] for row in range(len(states))])
    np.testing.assert_allclose(batch["state"][:, 0], expected_anchor)
    np.testing.assert_allclose(batch["state"][:, 1], states)


def test_parquet_stats_keep_absolute_states_without_previous_state_keys(tmp_path: pathlib.Path):
    root = _dataset_root(tmp_path)
    data_config = _data_config(root, previous_state_keys=())
    states, _ = _write_dataset(root)

    loader, _ = compute_norm_stats.create_parquet_dataloader(data_config, _HORIZON, batch_size=1000, dataset_root=root)
    (batch,) = list(loader)

    assert batch["state"].shape == (len(states), _DIM)
    np.testing.assert_allclose(batch["state"], states)


class _ImageAdapter(transforms.DataTransformFn):
    """Stands in for an image/prompt adapter: not a state/action transform."""

    def __call__(self, data: dict) -> dict:
        return data


def test_state_action_transform_whitelist_covers_the_frame_relative_module():
    whitelisted = compute_norm_stats._STATE_ACTION_TRANSFORM_TYPES

    assert xtac_umi_policy.XtacUmiStateActions in whitelisted
    assert xtac_umi_frame_relative_policy.XtacUmiStateActions in whitelisted
    assert xtac_umi_frame_relative_policy.XtacUmiFrameRelativePoses in whitelisted
    # The frame-relative design replaced the old SE(3)-relative actions.
    assert not any("RelativeActions" in transform.__name__ for transform in whitelisted)


def test_parquet_path_applies_the_whitelisted_transforms_in_config_order():
    inputs = [
        xtac_umi_frame_relative_policy.XtacUmiStateActions(),
        _ImageAdapter(),
        xtac_umi_frame_relative_policy.XtacUmiFrameRelativePoses(),
    ]

    assert compute_norm_stats._state_action_transforms(inputs) == [inputs[0], inputs[2]]


def test_parquet_path_rejects_an_unknown_state_anchor(tmp_path: pathlib.Path):
    root = _dataset_root(tmp_path)
    data_config = _data_config(root, state_anchor="first_frame")

    # Training raises on the same config (data_loader.lerobot_delta_timestamps); stats that
    # silently used another anchor would not match what the model is trained on.
    with pytest.raises(ValueError, match="state_anchor must be"):
        compute_norm_stats.create_parquet_dataloader(data_config, _HORIZON, dataset_root=root)


def test_parquet_path_rejects_a_previous_state_key_it_cannot_supply(tmp_path: pathlib.Path):
    root = _dataset_root(tmp_path)
    data_config = _data_config(root, previous_state_keys=("observation.state", "observation.extra"))

    with pytest.raises(ValueError, match="previous frame for the state column only"):
        compute_norm_stats.create_parquet_dataloader(data_config, _HORIZON, dataset_root=root)


def test_resolve_dataset_root_prefers_config_then_env(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    env_root, config_root = tmp_path / "env", tmp_path / "config"
    monkeypatch.delenv(_config.DATASET_ROOT_ENV, raising=False)
    assert _config.resolve_dataset_root(_config.DataConfig()) is None

    monkeypatch.setenv(_config.DATASET_ROOT_ENV, str(env_root))
    assert _config.resolve_dataset_root(_config.DataConfig()) == env_root
    assert _config.resolve_dataset_root(_config.DataConfig(dataset_root=str(config_root))) == config_root


def test_training_dataset_uses_env_dataset_root(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    seen = []

    class _StopError(Exception):
        pass

    def fake_metadata(repo_id, root=None):
        seen.append(root)
        raise _StopError

    monkeypatch.setenv(_config.DATASET_ROOT_ENV, str(tmp_path))
    monkeypatch.setattr(_data_loader.lerobot_dataset, "LeRobotDatasetMetadata", fake_metadata)
    data_config = dataclasses.replace(_data_config(_dataset_root(tmp_path)), dataset_root=None)

    with pytest.raises(_StopError):
        _data_loader.create_torch_dataset(data_config, _HORIZON, pi0_config.Pi0Config())
    assert seen == [tmp_path]
