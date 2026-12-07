"""Tests that the deployment state vector is in the policy's dim order.

This example exists because the Flexiv driver's dim order and the XTac-UMI
recording rig's dim order differ, and this repo resolved that by building the
vector in the rig's order here rather than regrouping dims downstream. If that
ever silently drifts, a trained checkpoint would drive the wrong dims — so the
order is pinned against the policy module's own slice constants.
"""

from __future__ import annotations

from unittest import mock

import numpy as np
import pytest

from openpi.policies import xtac_umi_policy

pytest.importorskip("lerobot", reason="robot client deps not installed")

from examples.bi_flexiv_rizon4_rt import recipe
from examples.xtac_umi_bi_flexiv_rizon4_rt import real_env

# The recording rig's feature order, per side in turn — see
# BiTaccapGripper.observation_features in xense-taccap-lerobot.
_RIG_ORDER = (
    "left_tcp.x",
    "left_tcp.y",
    "left_tcp.z",
    "left_tcp.r1",
    "left_tcp.r2",
    "left_tcp.r3",
    "left_tcp.r4",
    "left_tcp.r5",
    "left_tcp.r6",
    "left_gripper.pos",
    "right_tcp.x",
    "right_tcp.y",
    "right_tcp.z",
    "right_tcp.r1",
    "right_tcp.r2",
    "right_tcp.r3",
    "right_tcp.r4",
    "right_tcp.r5",
    "right_tcp.r6",
    "right_gripper.pos",
)


def test_state_keys_match_the_recording_rig_order():
    assert real_env.STATE_KEYS == _RIG_ORDER


def test_state_keys_match_the_policy_slices():
    """Same agreement, stated against the constants the transforms actually use."""
    keys = np.asarray(real_env.STATE_KEYS)

    assert len(keys) == xtac_umi_policy.STATE_DIM
    assert all(key.startswith("left_tcp.") for key in keys[xtac_umi_policy.LEFT_TCP])
    assert list(keys[xtac_umi_policy.LEFT_GRIPPER]) == ["left_gripper.pos"]
    assert all(key.startswith("right_tcp.") for key in keys[xtac_umi_policy.RIGHT_TCP])
    assert list(keys[xtac_umi_policy.RIGHT_GRIPPER]) == ["right_gripper.pos"]


def test_get_qpos_reads_the_named_keys_in_order():
    obs = {key: float(index) for index, key in enumerate(real_env.STATE_KEYS)}
    obs["some.other.key"] = 999.0  # driver dicts carry more than the 20 dims

    qpos = real_env.XtacUmiBiFlexivRizon4RTRealEnv.get_qpos(obs)

    assert qpos.dtype == np.float32
    np.testing.assert_array_equal(qpos, np.arange(xtac_umi_policy.STATE_DIM, dtype=np.float32))


def test_build_action_dict_round_trips_get_qpos():
    """The state read and the action write must agree on which dim is which."""
    values = np.linspace(-0.5, 0.5, xtac_umi_policy.STATE_DIM, dtype=np.float32)
    # Gripper dims are clipped to [0, 1], so give them in-range values or the
    # round trip would be testing the clip rather than the ordering.
    values[9], values[19] = 0.25, 0.75

    action_dict = real_env.XtacUmiBiFlexivRizon4RTRealEnv.build_action_dict(values)

    assert set(action_dict) == set(real_env.STATE_KEYS)
    np.testing.assert_allclose(real_env.XtacUmiBiFlexivRizon4RTRealEnv.get_qpos(action_dict), values, atol=1e-6)


def test_build_action_dict_clips_only_the_grippers():
    values = np.full(xtac_umi_policy.STATE_DIM, 5.0)
    values[9] = 5.0  # left gripper, over-open
    values[19] = -2.0  # right gripper, over-closed

    action_dict = real_env.XtacUmiBiFlexivRizon4RTRealEnv.build_action_dict(values)

    assert action_dict["left_gripper.pos"] == pytest.approx(1.0)
    assert action_dict["right_gripper.pos"] == pytest.approx(0.0)
    # TCP values pass through verbatim, same convention as bi_flexiv_rizon4_rt.
    assert action_dict["left_tcp.x"] == pytest.approx(5.0)
    assert action_dict["right_tcp.r6"] == pytest.approx(5.0)


def test_build_action_dict_rejects_wrong_shape():
    with pytest.raises(ValueError, match="Expected a 20D action"):
        real_env.XtacUmiBiFlexivRizon4RTRealEnv.build_action_dict(np.zeros(18))


@pytest.fixture
def bench_config():
    return recipe.load_robot_config("forward-04", enable_tactile=False)


@pytest.mark.parametrize(
    ("use_head_camera", "discover_wrists"),
    [(False, True), (True, True), (True, False)],
    ids=["wrist-only", "head-with-autodiscovery", "head-with-explicit-wrists"],
)
def test_camera_selection_during_construction_and_observation(
    monkeypatch, *, use_head_camera, discover_wrists
):
    bench_config = recipe.load_robot_config("forward-04", enable_tactile=False, auto_discover_cameras=discover_wrists)
    wrist_names = {"left_wrist", "right_wrist"}
    if not discover_wrists:
        bench_config.cameras.update(dict.fromkeys(wrist_names, bench_config.cameras["head"]))
    original_cameras = bench_config.cameras.copy()
    head_names = {"head"} if use_head_camera else set()
    robot = mock.Mock()

    def build_robot(config):
        assert set(config.cameras) == head_names | (set() if discover_wrists else wrist_names)
        if config._taccap_autodiscover:
            config.cameras.update(dict.fromkeys(wrist_names, object()))
        robot.cameras = config.cameras.copy()
        return robot

    monkeypatch.setattr(real_env, "make_robot_from_config", build_robot)
    frame = np.zeros((2, 4, 3), dtype=np.uint8)
    robot.get_observation.return_value = {
        **dict.fromkeys(real_env.STATE_KEYS, 0.0),
        **dict.fromkeys((*wrist_names, "head", "head_depth"), frame),
    }

    environment = real_env.XtacUmiBiFlexivRizon4RTRealEnv(bench_config, use_head_camera=use_head_camera)

    assert bench_config.cameras == original_cameras
    assert set(robot.cameras) == wrist_names | head_names
    assert set(environment.get_observation()["images"]) == wrist_names | head_names
    robot.connect.assert_called_once_with(calibrate=False, go_to_start=bench_config.go_to_start)


def test_head_enabled_requires_head_in_recipe(monkeypatch, bench_config):
    bench_config.cameras.clear()
    build_robot = mock.Mock()
    monkeypatch.setattr(real_env, "make_robot_from_config", build_robot)

    with pytest.raises(ValueError, match=r"robot recipe.*'head'"):
        real_env.XtacUmiBiFlexivRizon4RTRealEnv(bench_config, use_head_camera=True)

    build_robot.assert_not_called()


@pytest.mark.parametrize("use_head_camera", [False, True])
def test_extra_recipe_camera_is_rejected_before_construction(monkeypatch, bench_config, *, use_head_camera):
    bench_config.cameras["side"] = bench_config.cameras["head"]
    build_robot = mock.Mock()
    monkeypatch.setattr(real_env, "make_robot_from_config", build_robot)

    with pytest.raises(RuntimeError, match=r"robot recipe.*side"):
        real_env.XtacUmiBiFlexivRizon4RTRealEnv(bench_config, use_head_camera=use_head_camera)

    build_robot.assert_not_called()


@pytest.mark.parametrize(
    ("use_head_camera", "actual_cameras"),
    [(False, ("left_wrist", "right_wrist", "side")), (True, ("left_wrist", "head"))],
)
def test_final_camera_set_is_checked_before_connect(monkeypatch, bench_config, use_head_camera, actual_cameras):
    robot = mock.Mock(cameras=dict.fromkeys(actual_cameras))
    monkeypatch.setattr(real_env, "make_robot_from_config", mock.Mock(return_value=robot))

    with pytest.raises(RuntimeError, match=r"Expected robot cameras .* after construction") as error:
        real_env.XtacUmiBiFlexivRizon4RTRealEnv(bench_config, use_head_camera=use_head_camera)

    assert repr(tuple(sorted(actual_cameras))) in str(error.value)
    robot.connect.assert_not_called()


def test_missing_head_frame_reports_available_wrist_frames(monkeypatch, bench_config):
    robot = mock.Mock(cameras=dict.fromkeys(("left_wrist", "right_wrist", "head")))
    monkeypatch.setattr(real_env, "make_robot_from_config", mock.Mock(return_value=robot))
    robot.get_observation.return_value = {
        **dict.fromkeys(real_env.STATE_KEYS, 0.0),
        **dict.fromkeys(("left_wrist", "right_wrist"), np.zeros((2, 4, 3), dtype=np.uint8)),
        "head": None,
    }
    environment = real_env.XtacUmiBiFlexivRizon4RTRealEnv(bench_config, setup_robot=False, use_head_camera=True)

    with pytest.raises(
        RuntimeError, match=r"Missing camera frames.*head.*Received frames from.*left_wrist.*right_wrist"
    ):
        environment.get_observation()
