import json
import logging

import pytest

from openpi.policies import policy_config
from openpi.training import config as _config


def _write_head_camera_sidecar(checkpoint_dir, *, trained_mode):
    assets = checkpoint_dir / "assets"
    assets.mkdir()
    (assets / "xtac_umi_head_camera.json").write_text(
        json.dumps(
            {
                "use_head_camera": trained_mode,
                "head_camera_key": "observation.images.head" if trained_mode else None,
                "head_valid_key": None,
            }
        )
    )


@pytest.mark.parametrize("mode", [False, True])
def test_matching_xtac_checkpoint_head_camera_sidecar(tmp_path, caplog, mode):
    config = _config.TrainConfig(name="xtac", data=_config.LeRobotXtacUmiDataConfig(use_head_camera=mode))
    _write_head_camera_sidecar(tmp_path, trained_mode=mode)

    with caplog.at_level(logging.WARNING):
        policy_config._check_xtac_head_camera(tmp_path, config)

    assert not caplog.records


@pytest.mark.parametrize("trained_mode", [False, True])
def test_mismatched_xtac_checkpoint_head_camera_sidecar(tmp_path, trained_mode):
    serve_mode = not trained_mode
    config = _config.TrainConfig(name="xtac", data=_config.LeRobotXtacUmiDataConfig(use_head_camera=serve_mode))
    _write_head_camera_sidecar(tmp_path, trained_mode=trained_mode)

    with pytest.raises(ValueError, match=rf"trained with use_head_camera={trained_mode}.*YAML.*={serve_mode}") as error:
        policy_config._check_xtac_head_camera(tmp_path, config)

    assert str(tmp_path) in str(error.value)


def test_missing_xtac_checkpoint_head_camera_sidecar_warns(tmp_path, caplog):
    config = _config.TrainConfig(name="xtac", data=_config.LeRobotXtacUmiDataConfig())

    with caplog.at_level(logging.WARNING):
        policy_config._check_xtac_head_camera(tmp_path, config)

    assert "no recorded training use_head_camera setting" in caplog.text
    assert str(tmp_path) in caplog.text


def test_nonboolean_head_camera_value_is_invalid(tmp_path):
    config = _config.TrainConfig(name="xtac", data=_config.LeRobotXtacUmiDataConfig())
    _write_head_camera_sidecar(tmp_path, trained_mode=0)

    with pytest.raises(ValueError, match="Expected a boolean use_head_camera"):
        policy_config._check_xtac_head_camera(tmp_path, config)


@pytest.mark.parametrize("mode", [False, True])
def test_xtac_policy_metadata_is_copied_with_actual_camera_setting(mode):
    metadata = {"robot": "flexiv", "xtac_umi_use_head_camera": not mode}
    config = _config.TrainConfig(
        name="xtac",
        data=_config.LeRobotXtacUmiDataConfig(use_head_camera=mode),
        policy_metadata=metadata,
    )

    assert policy_config._policy_metadata(config) == {"robot": "flexiv", "xtac_umi_use_head_camera": mode}
    assert config.policy_metadata["xtac_umi_use_head_camera"] is not mode


def test_xtac_policy_metadata_can_start_empty():
    config = _config.TrainConfig(name="xtac", data=_config.LeRobotXtacUmiDataConfig())

    assert policy_config._policy_metadata(config) == {"xtac_umi_use_head_camera": False}


def test_non_xtac_config_ignores_sidecar_and_preserves_metadata(tmp_path, caplog):
    metadata = {"robot": "aloha"}
    config = _config.TrainConfig(name="other", policy_metadata=metadata)
    _write_head_camera_sidecar(tmp_path, trained_mode="invalid")

    with caplog.at_level(logging.WARNING):
        policy_config._check_xtac_head_camera(tmp_path, config)

    assert not caplog.records
    assert policy_config._policy_metadata(config) is metadata
