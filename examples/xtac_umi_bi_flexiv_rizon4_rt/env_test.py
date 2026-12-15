from unittest import mock

import numpy as np
import pytest

pytest.importorskip("lerobot", reason="robot client deps not installed")

from examples.xtac_umi_bi_flexiv_rizon4_rt import env


@pytest.fixture
def real_env(monkeypatch):
    frame = np.broadcast_to(np.array([31, 61, 91], dtype=np.uint8), (1, 2, 3)).copy()
    raw = {
        "qpos": np.zeros(20, dtype=np.float32),
        "images": dict.fromkeys(("left_wrist", "right_wrist", "head"), frame),
    }
    constructor = mock.Mock(return_value=mock.Mock(get_observation=mock.Mock(return_value=raw)))
    monkeypatch.setattr(env, "XtacUmiBiFlexivRizon4RTRealEnv", constructor)
    return constructor, raw


def test_head_frame_is_resized_padded_and_converted_to_chw(real_env):
    constructor, _ = real_env
    config = mock.Mock()
    environment = env.XtacUmiBiFlexivRizon4RTEnvironment(
        config, render_height=4, render_width=4, setup_robot=False, use_head_camera=True
    )

    observation = environment.get_observation()

    constructor.assert_called_once_with(config, setup_robot=False, use_head_camera=True)
    assert set(observation["images"]) == {"left_wrist", "right_wrist", "head"}
    expected = np.zeros((3, 4, 4), dtype=np.uint8)
    expected[:, 1:3, :] = np.array([31, 61, 91])[:, None, None]
    np.testing.assert_array_equal(observation["images"]["head"], expected)


def test_head_frame_is_required_when_enabled(real_env):
    _, raw = real_env
    del raw["images"]["head"]
    environment = env.XtacUmiBiFlexivRizon4RTEnvironment(mock.Mock(), setup_robot=False, use_head_camera=True)

    with pytest.raises(RuntimeError, match=r"'head' is missing.*left_wrist.*right_wrist"):
        environment.get_observation()


def test_default_observation_only_contains_wrist_frames(real_env):
    constructor, _ = real_env
    config = mock.Mock()
    environment = env.XtacUmiBiFlexivRizon4RTEnvironment(config, setup_robot=False)

    assert set(environment.get_observation()["images"]) == {"left_wrist", "right_wrist"}
    constructor.assert_called_once_with(config, setup_robot=False, use_head_camera=False)
