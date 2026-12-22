"""No-hardware coverage for the XTac-UMI environment: cameras and frame pairing."""

from unittest import mock

import numpy as np
import pytest

pytest.importorskip("lerobot", reason="robot client deps not installed")

from examples.xtac_umi_bi_flexiv_rizon4_rt import env


@pytest.fixture
def real_env(monkeypatch):
    """A robot that reports its read count in qpos, so frame pairing is observable."""
    frame = np.broadcast_to(np.array([31, 61, 91], dtype=np.uint8), (1, 2, 3)).copy()
    raw = {
        "qpos": np.zeros(20, dtype=np.float32),
        "images": dict.fromkeys(("left_wrist", "right_wrist", "head"), frame),
    }

    class _FakeRealEnv:
        def __init__(self) -> None:
            self.resets = 0
            self.reads = 0

        def reset(self) -> None:
            self.resets += 1

        def get_observation(self) -> dict:
            self.reads += 1
            raw["qpos"] = np.full(20, self.reads, dtype=np.float32)
            return raw

    robot = _FakeRealEnv()
    constructor = mock.Mock(return_value=robot)
    monkeypatch.setattr(env, "XtacUmiBiFlexivRizon4RTRealEnv", constructor)
    return constructor, raw, robot


def test_head_frame_is_resized_padded_and_converted_to_chw(real_env):
    constructor, _, _ = real_env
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
    _, raw, _ = real_env
    del raw["images"]["head"]
    environment = env.XtacUmiBiFlexivRizon4RTEnvironment(mock.Mock(), setup_robot=False, use_head_camera=True)

    with pytest.raises(RuntimeError, match=r"'head' is missing.*left_wrist.*right_wrist"):
        environment.get_observation()


def test_default_observation_only_contains_wrist_frames(real_env):
    constructor, _, _ = real_env
    config = mock.Mock()
    environment = env.XtacUmiBiFlexivRizon4RTEnvironment(config, setup_robot=False)

    assert set(environment.get_observation()["images"]) == {"left_wrist", "right_wrist"}
    constructor.assert_called_once_with(config, setup_robot=False, use_head_camera=False)


def test_rt_moving_follows_the_robot_during_reset(real_env):
    _, _, wrapped = real_env
    wrapped.robot = mock.Mock(rt_moving=True)
    environment = env.XtacUmiBiFlexivRizon4RTEnvironment(mock.Mock(), setup_robot=False)
    assert environment.rt_moving
    wrapped.robot.rt_moving = False
    assert not environment.rt_moving


def test_default_state_is_one_frame(real_env):
    environment = env.XtacUmiBiFlexivRizon4RTEnvironment(mock.Mock(), setup_robot=False)

    assert environment.get_observation()["state"].shape == (20,)


def test_previous_state_pairs_consecutive_observations(real_env):
    environment = env.XtacUmiBiFlexivRizon4RTEnvironment(
        mock.Mock(), setup_robot=False, send_previous_state=True, state_anchor="previous_frame"
    )
    environment.reset()

    first = environment.get_observation()["state"]
    second = environment.get_observation()["state"]
    third = environment.get_observation()["state"]

    assert first.shape == (2, 20)
    # The first observation of an episode pairs the state with itself, as training does.
    np.testing.assert_array_equal(first[0], first[1])
    np.testing.assert_array_equal(second[0], first[1])
    np.testing.assert_array_equal(third[0], second[1])
    assert third[1, 0] == 3


def test_reset_starts_a_new_pair(real_env):
    _, _, robot = real_env
    environment = env.XtacUmiBiFlexivRizon4RTEnvironment(mock.Mock(), setup_robot=False, send_previous_state=True)
    environment.reset()
    environment.get_observation()
    environment.get_observation()

    environment.reset()
    state = environment.get_observation()["state"]

    assert robot.resets == 2
    np.testing.assert_array_equal(state[0], state[1])


def test_episode_start_anchor_holds_the_post_reset_state(real_env):
    """The training anchor is the episode's first frame, so deployment must not follow."""
    environment = env.XtacUmiBiFlexivRizon4RTEnvironment(
        mock.Mock(), setup_robot=False, send_previous_state=True, state_anchor="episode_start"
    )
    environment.reset()

    first = environment.get_observation()["state"]
    second = environment.get_observation()["state"]
    third = environment.get_observation()["state"]

    # The anchor stays at the first observation for the whole episode...
    np.testing.assert_array_equal(second[0], first[0])
    np.testing.assert_array_equal(third[0], first[0])
    # ...while the current frame keeps advancing (the fake reports the read count).
    assert first[1, 0] == 1
    assert second[1, 0] == 2
    assert third[1, 0] == 3


def test_two_frames_travel_with_the_head_camera(real_env):
    environment = env.XtacUmiBiFlexivRizon4RTEnvironment(
        mock.Mock(), setup_robot=False, use_head_camera=True, send_previous_state=True
    )
    environment.reset()

    observation = environment.get_observation()

    assert observation["state"].shape == (2, 20)
    assert set(observation["images"]) == {"left_wrist", "right_wrist", "head"}


def test_unknown_state_anchor_is_refused(real_env):
    with pytest.raises(ValueError, match="state_anchor must be one of"):
        env.XtacUmiBiFlexivRizon4RTEnvironment(mock.Mock(), setup_robot=False, state_anchor="first_frame")
