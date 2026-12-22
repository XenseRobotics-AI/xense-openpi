import json
from types import SimpleNamespace

from etils import epath
import pytest

from openpi.training import checkpoints
from openpi.training import config as _config
import openpi.transforms as transforms

_DELTA_MASK = transforms.make_bool_mask(9, -1, 9, -1)

# A rebased config still carries DataConfig's default state_anchor, which must not be recorded.
_REBASED = {
    "xtac_umi_policy": "rebased",
    "xtac_umi_action_horizon": 50,
    "state_anchor": "previous_frame",
    "xtac_umi_head_camera": _config.XtacUmiHeadCameraConfig(
        use_head_camera=False, head_camera_key=None, head_valid_key=None
    ),
    "data_transforms": transforms.Group(inputs=[transforms.DeltaActions(_DELTA_MASK)]),
}
_FRAME_RELATIVE = {
    "xtac_umi_policy": "frame_relative",
    "xtac_umi_action_horizon": 20,
    "xtac_umi_use_head_pose": True,
    "state_anchor": "episode_start",
    "xtac_umi_head_camera": _config.XtacUmiHeadCameraConfig(
        use_head_camera=True, head_camera_key="observation.images.head", head_valid_key=None
    ),
}
# The same frame-relative config, with every action measured from the current observation.
_CHUNK_RELATIVE = {**_FRAME_RELATIVE, "xtac_umi_action_representation": "chunk_relative"}


def _save_assets(tmp_path, monkeypatch, data_config) -> epath.Path:
    assets = epath.Path(tmp_path) / "assets"
    assets.mkdir()
    monkeypatch.setattr(checkpoints, "_split_params", lambda state: (state, {}))

    def save(step, items):
        items["assets"](assets)

    checkpoints.save_state(
        SimpleNamespace(save=save), object(), SimpleNamespace(data_config=lambda: data_config), step=1
    )
    return assets


@pytest.mark.parametrize(
    "expected",
    [
        {"use_head_camera": False, "head_camera_key": None, "head_valid_key": None},
        {"use_head_camera": True, "head_camera_key": "observation.images.head_left", "head_valid_key": None},
        {
            "use_head_camera": True,
            "head_camera_key": "observation.images.head",
            "head_valid_key": "observation.head_valid",
        },
    ],
)
def test_xtac_umi_head_camera_json(expected):
    data_config = _config.DataConfig(xtac_umi_head_camera=_config.XtacUmiHeadCameraConfig(**expected))

    assert json.loads(checkpoints._xtac_umi_head_camera_json(data_config)) == expected


def test_xtac_umi_head_camera_json_skips_other_configs():
    assert checkpoints._xtac_umi_head_camera_json(_config.DataConfig()) is None


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            _REBASED,
            {
                "action_space": "xtac_umi",
                "xtac_umi_policy": "rebased",
                "action_horizon": 50,
                "use_head_pose": False,
                "xtac_umi_use_head_camera": False,
                "use_delta_actions": True,
            },
        ),
        (
            # A rebased config trained on absolute actions, and without a head camera config.
            {"xtac_umi_policy": "rebased", "xtac_umi_action_horizon": 50},
            {
                "action_space": "xtac_umi",
                "xtac_umi_policy": "rebased",
                "action_horizon": 50,
                "use_head_pose": False,
                "xtac_umi_use_head_camera": False,
                "use_delta_actions": False,
            },
        ),
        (
            _FRAME_RELATIVE,
            {
                "action_space": "xtac_umi",
                "xtac_umi_policy": "frame_relative",
                "action_horizon": 20,
                "use_head_pose": True,
                "xtac_umi_use_head_camera": True,
                "state_anchor": "episode_start",
            },
        ),
        (
            # Only chunk-relative records the representation: frame-relative and rebased sidecars
            # written before it existed keep loading unchanged.
            _CHUNK_RELATIVE,
            {
                "action_space": "xtac_umi",
                "xtac_umi_policy": "frame_relative",
                "action_horizon": 20,
                "use_head_pose": True,
                "xtac_umi_use_head_camera": True,
                "state_anchor": "episode_start",
                "action_representation": "chunk_relative",
            },
        ),
    ],
)
def test_xtac_umi_policy_description(kwargs, expected):
    assert checkpoints.xtac_umi_policy_description(_config.DataConfig(**kwargs)) == expected


def test_xtac_umi_policy_description_skips_other_configs():
    assert checkpoints.xtac_umi_policy_description(_config.DataConfig()) is None


def test_save_state_writes_head_camera_json_as_checkpoint_asset(tmp_path, monkeypatch):
    config = _config.DataConfig(
        xtac_umi_head_camera=_config.XtacUmiHeadCameraConfig(
            use_head_camera=False, head_camera_key=None, head_valid_key=None
        )
    )

    assets = _save_assets(tmp_path, monkeypatch, config)

    assert json.loads((assets / "xtac_umi_head_camera.json").read_text()) == {
        "use_head_camera": False,
        "head_camera_key": None,
        "head_valid_key": None,
    }


@pytest.mark.parametrize("kwargs", [_REBASED, _FRAME_RELATIVE, _CHUNK_RELATIVE])
def test_save_state_writes_policy_json_as_checkpoint_asset(tmp_path, monkeypatch, kwargs):
    data_config = _config.DataConfig(**kwargs)

    assets = _save_assets(tmp_path, monkeypatch, data_config)

    assert json.loads((assets / "xtac_umi_policy.json").read_text()) == checkpoints.xtac_umi_policy_description(
        data_config
    )


def test_save_state_skips_policy_json_for_other_configs(tmp_path, monkeypatch):
    assets = _save_assets(tmp_path, monkeypatch, _config.DataConfig())

    assert not (assets / "xtac_umi_policy.json").exists()


@pytest.mark.parametrize("representation", [None, "frame_relative"])
def test_frame_relative_description_omits_the_chained_representation(representation):
    """A frame-relative checkpoint keeps its pre-existing contract: no representation key."""
    data_config = _config.DataConfig(
        xtac_umi_policy="frame_relative",
        xtac_umi_action_horizon=20,
        xtac_umi_action_representation=representation,
    )

    assert "action_representation" not in checkpoints.xtac_umi_policy_description(data_config)


def test_xtac_umi_policy_description_rejects_an_unknown_action_representation():
    data_config = _config.DataConfig(xtac_umi_policy="frame_relative", xtac_umi_action_representation="absolute")

    with pytest.raises(ValueError, match="xtac_umi_action_representation must be"):
        checkpoints.xtac_umi_policy_description(data_config)


def test_xtac_umi_policy_description_rejects_an_action_representation_on_rebased():
    data_config = _config.DataConfig(xtac_umi_policy="rebased", xtac_umi_action_representation="chunk_relative")

    with pytest.raises(ValueError, match="has no frame-relative action representation"):
        checkpoints.xtac_umi_policy_description(data_config)
