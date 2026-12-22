import json
import logging

import pytest

import openpi.models.pi0_config as pi0_config
from openpi.policies import policy_config
from openpi.training import config as _config
import openpi.transforms as transforms

_DELTA_MASK = transforms.make_bool_mask(9, -1, 9, -1)

_REBASED_RECORD = {
    "action_space": "xtac_umi",
    "xtac_umi_policy": "rebased",
    "action_horizon": 50,
    "use_head_pose": False,
    "xtac_umi_use_head_camera": False,
    "use_delta_actions": True,
}

_FRAME_RELATIVE_RECORD = {
    "action_space": "xtac_umi",
    "xtac_umi_policy": "frame_relative",
    "action_horizon": 20,
    "use_head_pose": True,
    "xtac_umi_use_head_camera": True,
    "state_anchor": "episode_start",
}

# Serve-side settings of a frame-relative config matching _FRAME_RELATIVE_RECORD.
_FRAME_RELATIVE = {
    "policy": "frame_relative",
    "horizon": 20,
    "use_head_pose": True,
    "use_head_camera": True,
    "state_anchor": "episode_start",
}

# The same frame-relative policy, with every action measured from the current observation.
_CHUNK_RELATIVE_RECORD = {**_FRAME_RELATIVE_RECORD, "action_representation": "chunk_relative"}
_CHUNK_RELATIVE = {**_FRAME_RELATIVE, "action_representation": "chunk_relative"}


def _data_config(
    policy: str = "rebased",
    *,
    horizon: int = 50,
    use_head_pose: bool = False,
    state_anchor: str | None = None,
    use_head_camera: bool = False,
    delta: bool = True,
    action_representation: str | None = None,
) -> _config.DataConfig:
    return _config.DataConfig(
        xtac_umi_policy=policy,
        xtac_umi_action_horizon=horizon,
        xtac_umi_use_head_pose=use_head_pose,
        xtac_umi_action_representation=action_representation,
        state_anchor=state_anchor,
        xtac_umi_head_camera=_config.XtacUmiHeadCameraConfig(
            use_head_camera,
            "observation.images.head" if use_head_camera else None,
            None,
        ),
        data_transforms=transforms.Group(inputs=[transforms.DeltaActions(_DELTA_MASK)] if delta else []),
    )


def _train_config(*, horizon: int = 50, **kwargs) -> _config.TrainConfig:
    return _config.TrainConfig(name="xtac", model=pi0_config.Pi0Config(action_horizon=horizon), **kwargs)


def _head_camera_record(*, use_head_camera):
    return {
        "use_head_camera": use_head_camera,
        "head_camera_key": "observation.images.head" if use_head_camera else None,
        "head_valid_key": None,
    }


def _write_assets(checkpoint_dir, *, policy_record=None, head_camera_record=None):
    assets = checkpoint_dir / "assets"
    assets.mkdir(exist_ok=True)
    if policy_record is not None:
        (assets / "xtac_umi_policy.json").write_text(json.dumps(policy_record))
    if head_camera_record is not None:
        (assets / "xtac_umi_head_camera.json").write_text(json.dumps(head_camera_record))


def _write_matching_assets(checkpoint_dir, data_config, *, policy_record):
    """Assets whose head camera sidecar agrees with the serve config, so only the policy record can fail."""
    _write_assets(
        checkpoint_dir,
        policy_record=policy_record,
        head_camera_record=_head_camera_record(use_head_camera=data_config.xtac_umi_head_camera.use_head_camera),
    )


def _check(checkpoint_dir, data_config):
    policy_config._check_xtac_umi_policy(
        checkpoint_dir, _train_config(horizon=data_config.xtac_umi_action_horizon), data_config
    )


@pytest.mark.parametrize(
    ("record", "overrides"),
    [(_REBASED_RECORD, {}), (_FRAME_RELATIVE_RECORD, _FRAME_RELATIVE), (_CHUNK_RELATIVE_RECORD, _CHUNK_RELATIVE)],
)
def test_matching_checkpoint(tmp_path, caplog, record, overrides):
    data_config = _data_config(**overrides)
    _write_matching_assets(tmp_path, data_config, policy_record=record)

    with caplog.at_level(logging.WARNING):
        _check(tmp_path, data_config)

    assert not caplog.records


@pytest.mark.parametrize(
    ("record", "overrides", "key"),
    [
        (_REBASED_RECORD, {"policy": "frame_relative"}, "xtac_umi_policy"),
        (_REBASED_RECORD, {"horizon": 20}, "action_horizon"),
        (_REBASED_RECORD, {"use_head_pose": True}, "use_head_pose"),
        (_REBASED_RECORD, {"use_head_camera": True}, "xtac_umi_use_head_camera"),
        (_REBASED_RECORD, {"delta": False}, "use_delta_actions"),
        (_FRAME_RELATIVE_RECORD, {**_FRAME_RELATIVE, "state_anchor": "previous_frame"}, "state_anchor"),
    ],
)
def test_mismatched_xtac_umi_policy_settings_are_rejected(tmp_path, record, overrides, key):
    data_config = _data_config(**overrides)
    _write_matching_assets(tmp_path, data_config, policy_record=record)

    with pytest.raises(ValueError, match=rf"trained with {key}="):
        _check(tmp_path, data_config)


def test_rebased_absolute_actions_are_allowed(tmp_path, caplog):
    data_config = _data_config(delta=False)
    _write_matching_assets(tmp_path, data_config, policy_record={**_REBASED_RECORD, "use_delta_actions": False})

    with caplog.at_level(logging.WARNING):
        _check(tmp_path, data_config)

    assert not caplog.records


@pytest.mark.parametrize("overrides", [{}, _FRAME_RELATIVE], ids=["rebased", "frame_relative"])
def test_missing_xtac_umi_policy_asset_warns(tmp_path, caplog, overrides):
    with caplog.at_level(logging.WARNING):
        _check(tmp_path, _data_config(**overrides))

    assert "no recorded xtac_umi_policy settings" in caplog.text
    assert str(tmp_path) in caplog.text


def test_legacy_checkpoint_still_validates_head_camera(tmp_path):
    data_config = _data_config(use_head_camera=True)
    _write_assets(tmp_path, head_camera_record=_head_camera_record(use_head_camera=False))

    with pytest.raises(ValueError, match=r"trained with use_head_camera=False.*YAML.*=True"):
        _check(tmp_path, data_config)


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("not json", "Invalid XTac-UMI policy metadata"),
        ("[]", "Expected a JSON object"),
        (
            json.dumps({key: value for key, value in _REBASED_RECORD.items() if key != "use_head_pose"}),
            "Missing use_head_pose",
        ),
        # An anchor next to a single-frame policy is not part of the rebased record.
        (json.dumps({**_REBASED_RECORD, "state_anchor": "previous_frame"}), r"Unexpected keys \['state_anchor'\]"),
        (json.dumps({**_REBASED_RECORD, "use_head_pose": 0}), "trained with use_head_pose=0"),
    ],
)
def test_invalid_xtac_umi_policy_asset(tmp_path, contents, message):
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "xtac_umi_policy.json").write_text(contents)

    with pytest.raises(ValueError, match=message):
        _check(tmp_path, _data_config())


def test_action_horizon_must_match_the_model(tmp_path):
    with pytest.raises(ValueError, match=r"action_horizon=20.*model produces 50-step chunks"):
        policy_config._check_xtac_umi_policy(tmp_path, _train_config(horizon=50), _data_config(horizon=20))


@pytest.mark.parametrize("mode", [False, True])
def test_matching_xtac_checkpoint_head_camera_sidecar(tmp_path, caplog, mode):
    _write_assets(tmp_path, head_camera_record=_head_camera_record(use_head_camera=mode))

    with caplog.at_level(logging.WARNING):
        policy_config._check_xtac_head_camera(tmp_path, _data_config(use_head_camera=mode))

    assert not caplog.records


@pytest.mark.parametrize("trained_mode", [False, True])
def test_mismatched_xtac_checkpoint_head_camera_sidecar(tmp_path, trained_mode):
    serve_mode = not trained_mode
    _write_assets(tmp_path, head_camera_record=_head_camera_record(use_head_camera=trained_mode))

    with pytest.raises(ValueError, match=rf"trained with use_head_camera={trained_mode}.*YAML.*={serve_mode}") as error:
        policy_config._check_xtac_head_camera(tmp_path, _data_config(use_head_camera=serve_mode))

    assert str(tmp_path) in str(error.value)


def test_missing_xtac_checkpoint_head_camera_sidecar_warns(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        policy_config._check_xtac_head_camera(tmp_path, _data_config())

    assert "no recorded training use_head_camera setting" in caplog.text
    assert str(tmp_path) in caplog.text


def test_nonboolean_head_camera_value_is_invalid(tmp_path):
    _write_assets(tmp_path, head_camera_record={**_head_camera_record(use_head_camera=False), "use_head_camera": 0})

    with pytest.raises(ValueError, match="Expected a boolean use_head_camera"):
        policy_config._check_xtac_head_camera(tmp_path, _data_config())


def test_rebased_metadata_forces_policy_settings_and_keeps_other_keys():
    metadata = {
        "robot": "flexiv",
        "action_space": "bi_flexiv",
        "action_horizon": 1,
        "state_anchor": "episode_start",
    }
    config = _train_config(policy_metadata=metadata)

    assert policy_config._policy_metadata(config, _data_config()) == {
        "robot": "flexiv",
        "action_space": "xtac_umi",
        "xtac_umi_policy": "rebased",
        "action_horizon": 50,
        "use_head_pose": False,
        "xtac_umi_use_head_camera": False,
    }
    assert config.policy_metadata == metadata


def test_frame_relative_metadata_carries_state_anchor():
    data_config = _data_config(**_FRAME_RELATIVE)

    assert policy_config._policy_metadata(_train_config(horizon=20), data_config) == {
        "action_space": "xtac_umi",
        "xtac_umi_policy": "frame_relative",
        "action_horizon": 20,
        "use_head_pose": True,
        "xtac_umi_use_head_camera": True,
        "state_anchor": "episode_start",
    }


def test_non_xtac_config_ignores_sidecars_and_preserves_metadata(tmp_path, caplog):
    metadata = {"robot": "aloha"}
    config = _train_config(policy_metadata=metadata)
    data_config = _config.DataConfig()
    _write_assets(tmp_path, policy_record="invalid", head_camera_record=_head_camera_record(use_head_camera="invalid"))

    with caplog.at_level(logging.WARNING):
        policy_config._check_xtac_umi_policy(tmp_path, config, data_config)

    assert not caplog.records
    assert policy_config._policy_metadata(config, data_config) is metadata


def test_chunk_relative_checkpoint_is_refused_by_a_frame_relative_serve_config(tmp_path):
    data_config = _data_config(**_FRAME_RELATIVE)
    _write_matching_assets(tmp_path, data_config, policy_record=_CHUNK_RELATIVE_RECORD)

    with pytest.raises(ValueError, match=r"Unexpected keys \['action_representation'\]"):
        _check(tmp_path, data_config)


def test_frame_relative_checkpoint_is_refused_by_a_chunk_relative_serve_config(tmp_path):
    data_config = _data_config(**_CHUNK_RELATIVE)
    _write_matching_assets(tmp_path, data_config, policy_record=_FRAME_RELATIVE_RECORD)

    with pytest.raises(ValueError, match="Missing action_representation"):
        _check(tmp_path, data_config)


def test_recorded_action_representation_must_match(tmp_path):
    data_config = _data_config(**_CHUNK_RELATIVE)
    _write_matching_assets(
        tmp_path,
        data_config,
        policy_record={**_CHUNK_RELATIVE_RECORD, "action_representation": "frame_relative"},
    )

    with pytest.raises(ValueError, match="trained with action_representation="):
        _check(tmp_path, data_config)


def test_missing_sidecar_refuses_a_chunk_relative_serve_config(tmp_path, caplog):
    """Nothing records how a legacy checkpoint encodes actions, so chunk-relative cannot be assumed."""
    with pytest.raises(ValueError, match="cannot be served as a chunk-relative policy"):
        _check(tmp_path, _data_config(**_CHUNK_RELATIVE))

    assert not caplog.records


def test_chunk_relative_metadata_wins_over_a_stale_policy_metadata_value():
    data_config = _data_config(**_CHUNK_RELATIVE)
    config = _train_config(horizon=20, policy_metadata={"action_representation": "frame_relative"})

    metadata = policy_config._policy_metadata(config, data_config)

    assert metadata == _CHUNK_RELATIVE_RECORD


@pytest.mark.parametrize("overrides", [{}, _FRAME_RELATIVE], ids=["rebased", "frame_relative"])
def test_non_chunk_metadata_drops_a_stale_action_representation(overrides):
    """Only a chunk-relative policy advertises one, so a stale YAML key must not reach a client."""
    data_config = _data_config(**overrides)
    config = _train_config(
        horizon=data_config.xtac_umi_action_horizon,
        policy_metadata={"robot": "flexiv", "action_representation": "chunk_relative"},
    )

    metadata = policy_config._policy_metadata(config, data_config)

    assert "action_representation" not in metadata
    assert metadata["robot"] == "flexiv"
