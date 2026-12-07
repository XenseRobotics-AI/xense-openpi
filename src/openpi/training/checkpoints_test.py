import json
from types import SimpleNamespace

from etils import epath
import pytest

from openpi.training import checkpoints
from openpi.training import config as _config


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


def test_save_state_writes_head_camera_json_as_checkpoint_asset(tmp_path, monkeypatch):
    assets = epath.Path(tmp_path) / "assets"
    assets.mkdir()
    config = _config.DataConfig(
        xtac_umi_head_camera=_config.XtacUmiHeadCameraConfig(
            use_head_camera=False, head_camera_key=None, head_valid_key=None
        )
    )
    monkeypatch.setattr(checkpoints, "_split_params", lambda state: (state, {}))

    def save(step, items):
        items["assets"](assets)

    checkpoints.save_state(SimpleNamespace(save=save), object(), SimpleNamespace(data_config=lambda: config), step=1)

    assert json.loads((assets / "xtac_umi_head_camera.json").read_text()) == {
        "use_head_camera": False,
        "head_camera_key": None,
        "head_valid_key": None,
    }
