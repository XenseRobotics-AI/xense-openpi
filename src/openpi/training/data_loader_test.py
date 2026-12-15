import dataclasses
import itertools
import re
from types import SimpleNamespace
import unittest.mock

import jax
import lerobot.datasets.lerobot_dataset as lerobot_dataset
import pytest
import torch

from openpi.models import pi0_config
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader
import openpi.transforms as _transforms


def test_torch_data_loader():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 16)

    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=4,
        num_batches=2,
    )
    batches = list(loader)

    assert len(batches) == 2
    for batch in batches:
        assert all(x.shape[0] == 4 for x in jax.tree.leaves(batch))


def test_torch_data_loader_infinite():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 4)

    loader = _data_loader.TorchDataLoader(dataset, local_batch_size=4)
    data_iter = iter(loader)

    for _ in range(10):
        _ = next(data_iter)


def test_torch_data_loader_parallel():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 10)

    loader = _data_loader.TorchDataLoader(dataset, local_batch_size=4, num_batches=2, num_workers=2)
    batches = list(loader)

    assert len(batches) == 2

    for batch in batches:
        assert all(x.shape[0] == 4 for x in jax.tree.leaves(batch))


def test_torch_worker_batches_use_shared_memory_and_numpy_views_are_zero_copy():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 4)
    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=2,
        num_batches=1,
        num_workers=2,
        framework="pytorch",
    )

    data_iter = iter(loader.torch_loader)
    batch = next(data_iter)
    del data_iter

    for tensor in jax.tree.leaves(batch):
        assert isinstance(tensor, torch.Tensor)
        assert tensor.device.type == "cpu"
        assert tensor.is_shared()

        numpy_view = _data_loader._to_numpy_view(tensor)
        assert numpy_view.__array_interface__["data"][0] == tensor.data_ptr()


def test_torch_data_loader_close_shuts_down_workers():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 4)
    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=2,
        num_workers=2,
        framework="pytorch",
    )

    data_iter = iter(loader)
    _ = next(data_iter)
    workers = tuple(loader._active_iterator._workers)
    assert all(worker.is_alive() for worker in workers)

    data_iter.close()

    assert loader._active_iterator is None
    assert loader.torch_loader._iterator is None
    assert all(not worker.is_alive() for worker in workers)


def test_with_fake_dataset():
    config = _config.get_config("debug_pi05")

    loader = _data_loader.create_data_loader(config, skip_norm_stats=True, num_batches=2)
    batches = list(loader)

    assert len(batches) == 2

    for batch in batches:
        assert all(x.shape[0] == config.batch_size for x in jax.tree.leaves(batch))

    for _, actions in batches:
        assert actions.shape == (config.batch_size, config.model.action_horizon, config.model.action_dim)


def test_with_real_dataset():
    config = _config.get_config("debug_pi05")
    config = dataclasses.replace(config, batch_size=4)

    loader = _data_loader.create_data_loader(
        config,
        # Skip since we may not have the data available.
        skip_norm_stats=True,
        num_batches=2,
        shuffle=True,
    )
    # Make sure that we can get the data config.
    assert loader.data_config().repo_id == config.data.repo_id

    batches = list(loader)

    assert len(batches) == 2

    for _, actions in batches:
        assert actions.shape == (config.batch_size, config.model.action_horizon, config.model.action_dim)


def _bi_flexiv_data_config(*, tactile: bool) -> _config.DataConfig:
    factory = _config.LeRobotBiFlexivDataConfig(
        repo_id="Xense/optical-module-insertion-0731",
        base_config=_config.DataConfig(prompt_from_task=True, tactile=tactile),
    )
    return dataclasses.replace(
        _config.DataConfig(tactile=tactile),
        repack_transforms=factory.repack_transforms,
    )


# Current recorder naming: the tactile suffix is the jaw the pad sits on, from the sensor
# serial's parity (lerobot-xense `1146d034`).
_XENSE_VIDEO_KEYS = [
    "observation.images.head",
    "observation.images.left_wrist",
    "observation.images.right_wrist",
    "observation.images.left_tactile_left",
    "observation.images.left_tactile_right",
    "observation.images.right_tactile_left",
    "observation.images.right_tactile_right",
]

# Datasets recorded before that commit suffix the same four streams by USB enumeration
# order. Both spellings are on disk and TACTILE_KEY_MARKER has to catch either, so every
# test below runs against both rather than only the naming of the day.
_XENSE_VIDEO_KEYS_LEGACY = [
    "observation.images.head",
    "observation.images.left_wrist",
    "observation.images.right_wrist",
    "observation.images.left_tactile_0",
    "observation.images.left_tactile_1",
    "observation.images.right_tactile_0",
    "observation.images.right_tactile_1",
]

_VIDEO_KEY_SETS = pytest.mark.parametrize(
    "video_keys", [_XENSE_VIDEO_KEYS, _XENSE_VIDEO_KEYS_LEGACY], ids=["current", "legacy"]
)


@_VIDEO_KEY_SETS
def test_resolve_decode_video_keys_skips_tactile_by_default(video_keys):
    decode_keys = _data_loader._resolve_decode_video_keys(_bi_flexiv_data_config(tactile=False), video_keys)

    assert decode_keys == {
        "observation.images.head",
        "observation.images.left_wrist",
        "observation.images.right_wrist",
    }


@_VIDEO_KEY_SETS
def test_resolve_decode_video_keys_keeps_tactile_when_enabled(video_keys):
    decode_keys = _data_loader._resolve_decode_video_keys(_bi_flexiv_data_config(tactile=True), video_keys)

    assert decode_keys == set(video_keys)


def test_resolve_decode_video_keys_rejects_repack_that_needs_tactile():
    data_config = _config.DataConfig(
        tactile=False,
        repack_transforms=_transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": {
                            "head": "observation.images.head",
                            "left_tactile": "observation.images.left_tactile_left",
                        },
                        "state": "observation.state",
                    }
                )
            ]
        ),
    )

    with pytest.raises(ValueError, match=re.escape("observation.images.left_tactile_left")):
        _data_loader._resolve_decode_video_keys(data_config, _XENSE_VIDEO_KEYS)


_HEAD_VIDEO_KEY = "observation.images.head"
_HEAD_VALID_KEY = "observation.head_valid"


@pytest.fixture
def xtac_head_data_config(tmp_path, monkeypatch):
    monkeypatch.setattr(_config.ModelTransformFactory, "__call__", lambda self, model: _transforms.Group())
    factory = _config.LeRobotXtacUmiDataConfig(use_head_camera=True, head_valid_key=_HEAD_VALID_KEY)
    return factory.create(tmp_path, pi0_config.Pi0Config())


@pytest.mark.parametrize("dtype", ["bool", "int64", "float32"])
def test_validate_required_head_features_accepts_mixed_schema(tmp_path, xtac_head_data_config, dtype):
    metadata = SimpleNamespace(
        repo_id="example/mixed",
        root=tmp_path,
        features={
            _HEAD_VIDEO_KEY: {"dtype": "video", "shape": (480, 640, 3)},
            _HEAD_VALID_KEY: {"dtype": dtype, "shape": (1,)},
        },
    )

    _data_loader._validate_required_features(metadata, xtac_head_data_config)
    repack = xtac_head_data_config.repack_transforms.inputs[0].structure
    assert repack["images"]["head"] == _HEAD_VIDEO_KEY
    assert repack["head_valid"] == _HEAD_VALID_KEY
    assert _data_loader._resolve_decode_video_keys(xtac_head_data_config, _XENSE_VIDEO_KEYS) == {
        _HEAD_VIDEO_KEY,
        "observation.images.left_wrist",
        "observation.images.right_wrist",
    }


@pytest.mark.parametrize(
    ("key", "declaration", "expected_type"),
    [
        (_HEAD_VIDEO_KEY, None, "video feature"),
        (_HEAD_VIDEO_KEY, {"dtype": "image", "shape": (3, 2, 2)}, "video feature"),
        (_HEAD_VALID_KEY, None, "scalar feature"),
        (_HEAD_VALID_KEY, {"dtype": "video", "shape": (3, 2, 2)}, "scalar feature"),
        (_HEAD_VALID_KEY, {"dtype": "string", "shape": (1,)}, "scalar feature"),
        (_HEAD_VALID_KEY, {"dtype": "bool", "shape": (2,)}, "scalar feature"),
    ],
)
def test_validate_required_head_features_rejects_wrong_schema(
    tmp_path, xtac_head_data_config, key, declaration, expected_type
):
    features = {
        _HEAD_VIDEO_KEY: {"dtype": "video", "shape": (480, 640, 3)},
        _HEAD_VALID_KEY: {"dtype": "bool", "shape": (1,)},
    }
    if declaration is None:
        del features[key]
    else:
        features[key] = declaration
    metadata = SimpleNamespace(repo_id="example/mixed", root=tmp_path, features=features)

    with pytest.raises(ValueError, match=re.escape(key)) as error:
        _data_loader._validate_required_features(metadata, xtac_head_data_config)

    message = str(error.value)
    for fragment in (metadata.repo_id, str(tmp_path), expected_type, "re-based/merged", "use_head_camera: false"):
        assert fragment in message


def test_validate_required_features_skips_configs_without_requirements():
    _data_loader._validate_required_features(SimpleNamespace(), _config.DataConfig())


def test_create_torch_dataset_checks_schema_before_building_dataset(tmp_path, monkeypatch, xtac_head_data_config):
    repo_id = "example/wrist-only"
    data_config = dataclasses.replace(xtac_head_data_config, repo_id=repo_id, dataset_root=str(tmp_path))
    metadata = SimpleNamespace(repo_id=repo_id, root=tmp_path, features={})
    read_metadata = unittest.mock.Mock(return_value=metadata)
    build_dataset = unittest.mock.Mock()
    monkeypatch.setattr(lerobot_dataset, "LeRobotDatasetMetadata", read_metadata)
    monkeypatch.setattr(_data_loader, "SelectiveVideoLeRobotDataset", build_dataset)

    with pytest.raises(ValueError, match=re.escape(_HEAD_VIDEO_KEY)):
        _data_loader.create_torch_dataset(data_config, 50, pi0_config.Pi0Config())

    read_metadata.assert_called_once_with(repo_id, root=tmp_path)
    build_dataset.assert_not_called()


def test_selective_video_dataset_filters_query_timestamps():
    dataset_class = _data_loader.SelectiveVideoDatasetReader or _data_loader.SelectiveVideoLeRobotDataset
    base_class = _data_loader.DatasetReader or lerobot_dataset.LeRobotDataset
    dataset = dataset_class.__new__(dataset_class)
    dataset.decode_video_keys = frozenset({"observation.images.head"})

    with unittest.mock.patch.object(
        base_class,
        "_get_query_timestamps",
        return_value={key: [0.0] for key in _XENSE_VIDEO_KEYS},
    ):
        assert dataset._get_query_timestamps(0.0) == {"observation.images.head": [0.0]}


def test_selective_video_dataset_decodes_everything_by_default():
    # A construction site that forgets to set `decode_video_keys` must behave like a plain
    # LeRobotDataset, not silently decode nothing and hand the model missing images.
    dataset_class = _data_loader.SelectiveVideoDatasetReader or _data_loader.SelectiveVideoLeRobotDataset
    base_class = _data_loader.DatasetReader or lerobot_dataset.LeRobotDataset
    dataset = dataset_class.__new__(dataset_class)

    all_timestamps = {key: [0.0] for key in _XENSE_VIDEO_KEYS}
    with unittest.mock.patch.object(
        base_class,
        "_get_query_timestamps",
        return_value=all_timestamps,
    ):
        assert dataset._get_query_timestamps(0.0) == all_timestamps


@pytest.mark.parametrize("decode_keys", [None, frozenset({"observation.images.head"}), frozenset()])
def test_selective_dataset_getitem_decodes_only_selected_streams(tmp_path, monkeypatch, decode_keys):
    """Exercise the installed LeRobot's actual frame path without video I/O."""
    dataset = _data_loader.SelectiveVideoLeRobotDataset.__new__(_data_loader.SelectiveVideoLeRobotDataset)
    dataset.meta = SimpleNamespace(
        video_keys=_XENSE_VIDEO_KEYS,
        tasks=SimpleNamespace(iloc=[SimpleNamespace(name="test task")]),
        features={},
    )
    dataset.root = tmp_path
    dataset.episodes = None
    dataset.tolerance_s = 0.01
    dataset._video_backend = "pyav"
    dataset.delta_timestamps = None
    dataset.image_transforms = None
    dataset.writer = None
    dataset.decode_video_keys = decode_keys
    frames = [{key: torch.tensor(0) for key in ("episode_index", "index", "timestamp", "task_index")}]
    if _data_loader.DatasetReader is not None:
        dataset.reader = _data_loader.DatasetReader(
            meta=dataset.meta,
            root=tmp_path,
            episodes=None,
            tolerance_s=0.01,
            video_backend="pyav",
            delta_timestamps=None,
            image_transforms=None,
        )
        dataset.reader.hf_dataset = frames
        base_class = _data_loader.DatasetReader
    else:
        dataset.hf_dataset = frames
        dataset._lazy_loading = False
        dataset.delta_indices = None
        base_class = lerobot_dataset.LeRobotDataset

    queries = []

    def query_videos(self, timestamps, ep_idx):
        queries.append(timestamps)
        return {key: torch.zeros(3, 2, 2) for key in timestamps}

    monkeypatch.setattr(base_class, "_query_videos", query_videos)
    result = dataset[0]

    expected_keys = set(_XENSE_VIDEO_KEYS) if decode_keys is None else set(decode_keys)
    assert queries == [{key: [0.0] for key in expected_keys}]
    assert set(result) & set(_XENSE_VIDEO_KEYS) == expected_keys
    assert result["task"] == "test task"


def test_resolve_decode_video_keys_skips_unused_head_eye():
    config = _config.DataConfig(
        repack_transforms=_transforms.Group(
            inputs=[_transforms.RepackTransform({"images": {"head": "observation.images.head_left"}})]
        )
    )
    assert _data_loader._resolve_decode_video_keys(
        config, ["observation.images.head_left", "observation.images.head_right"]
    ) == {"observation.images.head_left"}


@pytest.mark.skipif(_data_loader.DatasetReader is None, reason="Installed LeRobot has no separate reader")
def test_selective_dataset_installs_reader_used_by_getitem(tmp_path):
    """Filtering on the dataset itself is ignored by LeRobot 0.5's reader."""
    dataset = _data_loader.SelectiveVideoLeRobotDataset.__new__(_data_loader.SelectiveVideoLeRobotDataset)
    dataset.meta = SimpleNamespace(fps=30)
    dataset.root = tmp_path
    dataset.episodes = None
    dataset.tolerance_s = 0.01
    dataset._video_backend = "pyav"
    dataset.delta_timestamps = None
    dataset.image_transforms = None
    dataset.decode_video_keys = frozenset({"observation.images.head"})
    original = _data_loader.DatasetReader.__new__(_data_loader.DatasetReader)
    original.hf_dataset = object()
    original._absolute_to_relative_idx = {10: 0}
    dataset.reader = original
    with unittest.mock.patch.object(lerobot_dataset.LeRobotDataset, "_ensure_reader", lambda self: self.reader):
        reader = dataset._ensure_reader()
        assert isinstance(reader, _data_loader.SelectiveVideoDatasetReader)
        assert reader.hf_dataset is original.hf_dataset
        assert reader._absolute_to_relative_idx is original._absolute_to_relative_idx
        assert reader.decode_video_keys == dataset.decode_video_keys
        dataset.decode_video_keys = frozenset()
        assert dataset._ensure_reader() is reader
        assert reader.decode_video_keys == frozenset()


def test_infinite_sampler_never_stops_and_permutes_each_pass():
    sampler = _data_loader.InfiniteSampler(10, shuffle=True, seed=0)

    it = iter(sampler)
    drawn = [next(it) for _ in range(35)]

    # Never raises StopIteration, and every pass is a permutation of the full index set,
    # so each sample is still seen exactly once per epoch.
    assert len(drawn) == 35
    for start in (0, 10, 20):
        assert sorted(drawn[start : start + 10]) == list(range(10))
    assert len(sampler) == 10


def test_infinite_sampler_without_shuffle_is_sequential():
    sampler = _data_loader.InfiniteSampler(4, shuffle=False, seed=0)

    it = iter(sampler)

    assert [next(it) for _ in range(10)] == [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]


def test_infinite_sampler_is_deterministic_for_a_seed():
    a = list(itertools.islice(iter(_data_loader.InfiniteSampler(16, shuffle=True, seed=7)), 40))
    b = list(itertools.islice(iter(_data_loader.InfiniteSampler(16, shuffle=True, seed=7)), 40))
    c = list(itertools.islice(iter(_data_loader.InfiniteSampler(16, shuffle=True, seed=8)), 40))

    assert a == b
    assert a != c


def test_torch_data_loader_defaults_to_out_of_order_delivery():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 16)

    loader = _data_loader.TorchDataLoader(dataset, local_batch_size=4, num_batches=2)

    # in_order=False is what removes the head-of-line stall every `num_workers` steps.
    assert loader.torch_loader.in_order is False
    assert isinstance(loader.torch_loader.sampler, _data_loader.InfiniteSampler)


def test_torch_data_loader_strict_batch_order_is_opt_in():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 16)

    loader = _data_loader.TorchDataLoader(dataset, local_batch_size=4, num_batches=2, strict_batch_order=True)

    assert loader.torch_loader.in_order is True


def test_torch_data_loader_keeps_an_explicit_sampler():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 16)
    sampler = torch.utils.data.SequentialSampler(range(16))

    loader = _data_loader.TorchDataLoader(dataset, local_batch_size=4, sampler=sampler, num_batches=2)

    # The PyTorch DDP path passes its own DistributedSampler; we must not override it.
    assert loader.torch_loader.sampler is sampler
