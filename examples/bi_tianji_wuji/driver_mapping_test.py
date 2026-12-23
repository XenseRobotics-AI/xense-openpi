"""Exercise actual LeRobot field conversion with fake native/SDK transports only."""

import dataclasses
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from examples.bi_tianji_wuji.env import TianjiWujiEnvironment
from examples.bi_tianji_wuji.recipe import load_robot_config
from examples.bi_tianji_wuji.schema import STAMP_CARD_ACTION_KEYS


def test_all_stamp_fields_through_real_drivers_without_connecting(monkeypatch, tmp_path):
    arm_module = pytest.importorskip("lerobot.robots.tianji_arm.tianji_arm")
    composite = pytest.importorskip("lerobot.robots.tianji_arm_wuji")
    hand_module = pytest.importorskip("lerobot.robots.wuji_hand.wuji_hand")

    def forbid_connect(*args, **kwargs):
        raise AssertionError("This test must never connect hardware or load the hand SDK")

    monkeypatch.setattr(arm_module.TianjiArm, "connect", forbid_connect)
    monkeypatch.setattr(hand_module.WujiHand, "connect", forbid_connect)
    monkeypatch.setattr(hand_module.WujiHand, "_load_sdk", forbid_connect)
    config = load_robot_config("stamp-card")
    config = dataclasses.replace(
        config,
        cameras={},
        calibration_dir=tmp_path,
        wuji=dataclasses.replace(config.wuji, calibration_dir=tmp_path),
    )
    robot = composite.TianjiArmWuji(config)
    native = Mock()
    native.submit_cartesian_targets.return_value = 1
    robot._native = native
    robot._is_connected = True
    monkeypatch.setattr(robot, "_require_native_ready", lambda: {"trajectory_active": False})
    monkeypatch.setattr(arm_module.TianjiArm, "complete_record_action", lambda self: {})

    # Distinct, non-axis-aligned rotations expose row/column or side swaps.
    rng = np.random.default_rng(5820)
    world_poses = []
    for translation in ([0.31, 0.22, 0.63], [0.46, -0.17, 0.58]):
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        rotation[:, -1] *= np.linalg.det(rotation)
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = rotation, translation
        world_poses.append(pose)
    base_poses = [
        np.linalg.inv(np.asarray(getattr(config, f"{side}_sdk_base_to_world")).reshape(4, 4)) @ pose
        for side, pose in zip(("left", "right"), world_poses, strict=True)
    ]
    robot._last_target_world = dict(zip(("left", "right"), world_poses, strict=True))
    native_state = {
        "tcp_left": base_poses[0].reshape(-1),
        "tcp_right": base_poses[1].reshape(-1),
        "q": np.arange(14) / 10,
        "dq": np.arange(14) / 100,
        "valid": True,
        "fault_code": 0,
    }
    monkeypatch.setattr(robot, "_native_state_dict", lambda: native_state)
    measured = np.arange(40, dtype=np.float64) / 100
    node_ids = [finger * 5 + joint for finger in range(5) for joint in range(1, 5)]
    for arm, hand in enumerate(robot.wuji._hands.values()):
        hand._is_connected = True
        hand._hand = object()
        hand._publisher = Mock()
        # Feedback arrival order is deliberately reversed; node IDs own order.
        frame = SimpleNamespace(
            joints=[
                SimpleNamespace(nid=nid, position=measured[arm * 20 + index])
                for index, nid in reversed(list(enumerate(node_ids)))
            ]
        )
        hand._latest_measured_positions = hand_module._joint_positions_from_frame(frame)
        hand._last_command_positions = np.zeros(20)
        hand._startup_position = np.zeros(20)
        hand._startup_started_at = time.monotonic() - 10
        hand._resume_blend_pending = False
        hand._joint_command_class = lambda position, velocity, effort: SimpleNamespace(
            position=position, velocity=velocity, effort=effort
        )
        monkeypatch.setattr(hand, "_schedule_device_positions", Mock())

    try:
        assert tuple(robot.action_features) == STAMP_CARD_ACTION_KEYS
        raw = robot.get_observation()
        raw.update({name: np.zeros((12, 16, 3), dtype=np.uint8) for name in ("head", "left_wrist", "right_wrist")})
        # Native dict insertion order must not determine model field order.
        monkeypatch.setattr(robot, "get_observation", lambda: dict(reversed(list(raw.items()))))
        env = TianjiWujiEnvironment(robot, dry_run=False, action_layout="stamp-card")
        expected = np.concatenate(
            [
                *[np.r_[pose[:3, 3], pose[:3, :2].T.reshape(-1)] for pose in world_poses],
                measured,
            ]
        )
        np.testing.assert_allclose(env.get_observation("stamp")["state"], expected, atol=2e-7)

        command = expected.astype(np.float32)
        command[:3] += [0.01, -0.02, 0.03]
        command[9:12] += [-0.04, 0.05, -0.06]
        command[18:] = np.linspace(0.01, 0.4, 40)
        env.validate_chunk(command[None])
        env.apply_action(command)
        left, right, active, updated = native.submit_cartesian_targets.call_args.args
        assert active == updated == [True, True]
        for arm, (side, actual) in enumerate(zip(("left", "right"), (left, right), strict=True)):
            wanted = world_poses[arm].copy()
            wanted[:3, 3] = command[arm * 9 : arm * 9 + 3]
            transform = np.asarray(getattr(config, f"{side}_sdk_base_to_world")).reshape(4, 4)
            np.testing.assert_allclose(np.asarray(actual).reshape(4, 4), np.linalg.inv(transform) @ wanted, atol=3e-7)
            hand = robot.wuji._hands[side]
            scheduled = hand._schedule_device_positions.call_args.args[0]
            np.testing.assert_allclose(scheduled, command[18 + arm * 20 : 38 + arm * 20])
            hand._publish_device_positions(scheduled)
            packet = hand._publisher.send.call_args.args[0]
            np.testing.assert_allclose([joint.position for joint in packet], command[18 + arm * 20 : 38 + arm * 20])
            assert all(joint.velocity == joint.effort == 0 for joint in packet)
    finally:
        robot._is_connected = False
        robot._native = None
        for hand in robot.wuji._hands.values():
            hand._is_connected = False
            hand._hand = hand._publisher = None
