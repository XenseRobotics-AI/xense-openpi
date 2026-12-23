"""Offline contract and lifecycle checks for the Tianji/Wuji client; these tests never connect hardware."""

import dataclasses
from importlib.util import find_spec
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from examples import run_config
from examples.bi_tianji_wuji import main as entry
from examples.bi_tianji_wuji import recipe
from examples.bi_tianji_wuji import safety
from examples.bi_tianji_wuji.env import TianjiWujiEnvironment
from examples.bi_tianji_wuji.main import RUNS_DIR
from examples.bi_tianji_wuji.main import Args
from examples.bi_tianji_wuji.main import run_episode
from examples.bi_tianji_wuji.schema import ACTION_KEYS
from examples.bi_tianji_wuji.schema import CAMERAS
from examples.bi_tianji_wuji.schema import action_to_dict
from examples.bi_tianji_wuji.schema import state_from_observation
from examples.bi_tianji_wuji.schema import validate_actions


@pytest.fixture(autouse=True)
def offline_finger_limits(monkeypatch):
    """Use distinct test bounds on GPU hosts without the hardware package."""
    if find_spec("wuji_retargeting") is None:
        limits = {
            key.removesuffix(".pos"): (-1.5 if "thumb" in key else -0.5, 1.5) for key in reversed(ACTION_KEYS[18:])
        }
        monkeypatch.setattr(safety, "load_finger_limits", lambda: limits)


def valid_chunk(n=50):
    chunk = np.zeros((n, 58), dtype=np.float32)
    chunk[:, [3, 7, 12, 16]] = 1  # identity rotations, first two columns
    chunk[:, 18:] = np.arange(40) / 10  # fingers are not gripper values in [0,1]
    return chunk


def fake_robot():
    state = valid_chunk(1)[0]
    raw = dict(reversed(list(zip(ACTION_KEYS, state, strict=True))))
    raw.update({name: np.full((24, 32, 3), (20, 40, 60), dtype=np.uint8) for name in CAMERAS})
    raw["left_joint_1.pos"] = 999  # diagnostic fields must not leak into state
    return Mock(
        action_features=dict.fromkeys(ACTION_KEYS, float),
        get_observation=Mock(side_effect=lambda: dict(raw)),
        wait_for_reset_completion=Mock(return_value=True),
    )


def test_state_is_read_fresh_from_robot_not_last_action():
    robot = fake_robot()
    measured = valid_chunk(1)[0]
    readings = iter([measured, measured + 0.05])
    robot.get_observation = Mock(
        side_effect=lambda: {
            **dict(zip(ACTION_KEYS, next(readings), strict=True)),
            **{name: np.zeros((24, 32, 3), dtype=np.uint8) for name in CAMERAS},
        }
    )
    environment = TianjiWujiEnvironment(robot, dry_run=False)
    np.testing.assert_array_equal(environment.get_observation("sort")["state"], measured)
    commanded = measured.copy()
    commanded[18:] += 1.0
    environment.apply_action(commanded)
    # The next state is the robot's new reading, not the command just sent.
    np.testing.assert_allclose(environment.get_observation("sort")["state"], measured + 0.05)
    assert robot.get_observation.call_count == 2


def test_explicit_state_order_and_finger_targets():
    robot = fake_robot()
    state = state_from_observation(robot.get_observation())
    np.testing.assert_array_equal(state, valid_chunk(1)[0])
    command = action_to_dict(state)
    assert command["l_index_finger_mcp_flex.pos"] == 0
    assert command["l_pinky_mcp_flex.pos"] == pytest.approx(0.8)
    assert command["l_ring_finger_mcp_flex.pos"] == pytest.approx(1.2)
    assert command["l_thumb_cmc_flex.pos"] == pytest.approx(1.6)
    assert command["r_thumb_ip.pos"] == pytest.approx(3.9)
    assert "left_gripper.pos" not in command


@pytest.mark.parametrize("shape", [(58,), (1, 20), (1, 64), (0, 58), (1, 1, 58)])
def test_invalid_action_shapes(shape):
    with pytest.raises(ValueError, match="shape"):
        validate_actions(np.zeros(shape))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_invalid_values_anywhere_in_chunk(bad):
    chunk = valid_chunk()
    chunk[-1, -1] = bad
    with pytest.raises(ValueError, match="finite"):
        validate_actions(chunk)


def test_degenerate_rotation_rejected():
    chunk = valid_chunk()
    chunk[20, 6:9] = chunk[20, 3:6]
    with pytest.raises(ValueError, match="rotation"):
        validate_actions(chunk)


def test_dry_run_suppresses_all_application_motion():
    robot = fake_robot()
    env = TianjiWujiEnvironment(robot, dry_run=True)
    env.connect()
    env.reset()
    env.hold()
    env.apply_action(valid_chunk(1)[0])
    observation = env.get_observation("sort")
    env.disconnect()
    robot.start_reset_to_initial_position.assert_not_called()
    robot.cancel.assert_not_called()
    robot.send_action.assert_not_called()
    robot.disconnect.assert_called_once()
    assert observation["state"].shape == (58,)
    assert observation["prompt"] == "sort"
    for frame in observation["images"].values():
        assert frame.shape == (3, 224, 224)
        assert frame.dtype == np.uint8
        np.testing.assert_array_equal(frame[:, 112, 112], [20, 40, 60])


def test_reset_waits_for_both_devices_and_timeout_prevents_inference(monkeypatch):
    robot = fake_robot()
    robot.wait_for_reset_completion.side_effect = [False, True]
    env = TianjiWujiEnvironment(robot, dry_run=False)
    env.reset()
    assert robot.wait_for_reset_completion.call_count == 2
    robot.wait_for_reset_completion.side_effect = None
    robot.wait_for_reset_completion.return_value = False
    ticks = iter([0.0, 16.0])
    monkeypatch.setattr("examples.bi_tianji_wuji.env.time.monotonic", lambda: next(ticks))
    policy = Mock()
    with pytest.raises(TimeoutError, match="reset"):
        run_episode(env, policy, Args(robot_recipe="block-sort"))
    policy.infer.assert_not_called()
    robot.send_action.assert_not_called()


def test_loop_exact_steps_fresh_observation_and_absolute_targets(monkeypatch):
    monkeypatch.setattr("examples.bi_tianji_wuji.main.time.sleep", lambda _: None)
    robot = fake_robot()
    env = TianjiWujiEnvironment(robot, dry_run=False)
    events = []
    robot.cancel.side_effect = lambda: events.append("hold")

    def infer(obs):
        assert events[-1] == "hold"
        events.append("infer")
        chunk = valid_chunk()
        chunk[:, 0] = 0.42
        chunk[:, 18:] = 0.1  # Within every physical finger limit.
        return {"actions": chunk}

    policy = Mock(infer=Mock(side_effect=infer))
    run_episode(env, policy, Args(robot_recipe="block-sort", action_horizon=2, max_episode_steps=3))
    assert robot.send_action.call_count == 3
    assert robot.get_observation.call_count == 3
    assert policy.infer.call_count == 2
    assert events == ["hold", "infer", "hold", "infer", "hold"]
    assert robot.send_action.call_args.args[0]["left_tcp.x"] == pytest.approx(0.42)


def test_continuous_mode_runs_past_step_limit_until_interrupted(monkeypatch):
    args = run_config.cli(
        entry.main,
        Args,
        RUNS_DIR,
        [
            "--args.run",
            "stamp-card",
            "--args.continuous",
            "--args.max-episode-steps",
            "1",
            "--args.action-horizon",
            "2",
        ],
    )
    args.validate()
    monkeypatch.setattr(entry.time, "sleep", lambda _: None)
    env = Mock()
    env.get_observation.return_value = {"state": np.zeros(58)}
    actions = valid_chunk(2)
    env.validate_chunk.return_value = actions
    policy = Mock()
    policy.infer.side_effect = [{"actions": actions}, {"actions": actions}, KeyboardInterrupt()]
    with pytest.raises(KeyboardInterrupt):
        run_episode(env, policy, args)
    assert env.apply_action.call_count == 4
    policy.reset.assert_called_once()
    env.reset.assert_called_once()


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("step", [0, 49])
def test_out_of_range_finger_rejects_whole_chunk(dry_run, step):
    robot = fake_robot()
    env = TianjiWujiEnvironment(robot, dry_run=dry_run)
    chunk = valid_chunk()
    chunk[:, 18:] = 0
    chunk[step, 18] = 35
    policy = Mock(infer=Mock(return_value={"actions": chunk}))
    with pytest.raises(ValueError, match=f"step={step}, l_index_finger_mcp_flex.pos=35"):
        run_episode(env, policy, Args(robot_recipe="block-sort", reset_on_start=False))
    robot.send_action.assert_not_called()


def test_chunk_limits_use_names_and_do_not_reject_velocity_or_rewrite():
    from examples.bi_tianji_wuji.safety import ChunkLimits
    from examples.bi_tianji_wuji.safety import load_finger_limits

    guard = ChunkLimits()
    chunk = valid_chunk(2)
    limits = load_finger_limits()
    for index, key in enumerate(ACTION_KEYS[18:], start=18):
        lower, upper = limits[key.removesuffix(".pos")]
        chunk[:, index] = [lower, upper]
    np.testing.assert_array_equal(guard.validate(chunk), chunk)


@pytest.mark.parametrize("failure", ["short", "late_nan", "timeout"])
def test_bad_chunk_never_partially_executes(failure):
    robot = fake_robot()
    env = TianjiWujiEnvironment(robot, dry_run=False)
    chunk = valid_chunk(2 if failure == "short" else 50)
    if failure == "late_nan":
        chunk[-1, -1] = np.nan
    policy = Mock(infer=Mock(return_value={"actions": chunk}))
    if failure == "timeout":
        policy.infer.side_effect = TimeoutError("network")
    with pytest.raises((ValueError, TimeoutError)):
        run_episode(env, policy, Args(robot_recipe="block-sort"))
    robot.send_action.assert_not_called()


@pytest.mark.parametrize("name", ["block-sort", "dry-run", "stamp-card"])
def test_run_yaml_and_cli_override(name):
    args = run_config.cli(
        lambda args: args,
        Args,
        RUNS_DIR,
        ["--args.run", name, "--args.host", "server", "--args.max-episode-steps", "7"],
    )
    args.validate()
    assert args.host == "server"
    assert args.max_episode_steps == 7
    assert args.dry_run == (name == "dry-run")


def test_stamp_card_limits_follow_recorded_joint_names():
    env = TianjiWujiEnvironment(fake_robot(), dry_run=False, action_layout="stamp-card")
    chunk = valid_chunk(1)
    chunk[:, 18:] = 0
    # -1 rad is legal for thumb abduction, but not index-finger abduction.
    # The block-sort layout would check index abduction at column 19 instead.
    chunk[0, 19] = -1.0
    np.testing.assert_array_equal(env.validate_chunk(chunk), chunk)
    chunk[0, 23] = -1.0
    with pytest.raises(ValueError, match=r"l_index_finger_mcp_abd\.pos=-1"):
        env.validate_chunk(chunk)


def test_stamp_card_recording_settings():
    args = run_config.load_defaults(Args, RUNS_DIR, ["--args.run", "stamp-card"])
    args.validate()
    assert args.expected_config == "pi05_base_bi_tianji_wuji_stamp_card_1221_h200"
    assert args.action_layout == args.robot_recipe == "stamp-card"
    assert args.task == "Take out the card paper, stamp it, and hand it over."
    assert (args.runtime_hz, args.action_horizon) == (30, 50)
    assert args.max_episode_steps == 18000
    assert not args.continuous
    bench = yaml.safe_load((recipe.RECIPES_DIR / "stamp-card.yaml").read_text())["robot"]
    assert bench["control_hz"] == 60
    assert bench["wuji_left_ip"] == "192.168.50.110:50001"
    assert bench["wuji_right_ip"] == "192.168.50.111:50001"
    assert bench["left_tool_kine"] == bench["right_tool_kine"] == [0, 0, -80, 0, 0, 0]
    for name, serial in zip(CAMERAS, ("834412071827", "262622275268", "262622270932"), strict=True):
        camera = bench["cameras"][name]
        assert camera["serial_number_or_name"] == serial
        assert (camera["width"], camera["height"], camera["fps"]) == (640, 480, 30)
        assert not camera["use_depth"]
        if name != "head":
            assert not camera["enable_auto_exposure"]
            assert (camera["exposure"], camera["gain"]) == (20000, 128)


def test_stamp_card_run_uses_recorded_order_for_inference_and_commands(monkeypatch, tmp_path):
    args = run_config.load_defaults(Args, RUNS_DIR, ["--args.run", "stamp-card"])
    args = dataclasses.replace(args, max_episode_steps=1, log_file=str(tmp_path / "stamp.log"))
    robot = fake_robot()
    raw = robot.get_observation()
    chunk = valid_chunk()
    chunk[:, 18:] = np.arange(40) / 100
    # Column 19 is thumb abduction. An index-finger limit here would reject this target.
    chunk[0, 19] = -1.0
    policy = Mock(
        get_server_metadata=Mock(return_value={"config": args.expected_config}),
        infer=Mock(return_value={"actions": chunk}),
    )
    monkeypatch.setitem(sys.modules, "lerobot.robots.tianji_arm_wuji", SimpleNamespace(TianjiArmWuji=lambda _: robot))
    monkeypatch.setattr(recipe, "load_robot_config", lambda _: SimpleNamespace(command_timeout_s=0.5))
    monkeypatch.setitem(
        sys.modules, "xense_client.websocket_client_policy", SimpleNamespace(WebsocketClientPolicy=lambda **_: policy)
    )
    monkeypatch.setattr(entry.time, "sleep", lambda _: None)
    entry.main(args)
    observation = policy.infer.call_args.args[0]
    command = robot.send_action.call_args.args[0]
    assert observation["prompt"] == args.task
    # Independent TW-Record-1208 order, with a shuffled driver dict and extra state fields.
    joints = ["thumb_cmc_flex", "thumb_cmc_abd", "thumb_mcp", "thumb_ip"]
    for finger in ("index_finger", "middle_finger", "ring_finger", "pinky"):
        joints.extend(f"{finger}_{axis}" for axis in ("mcp_flex", "mcp_abd", "pip", "dip"))
    keys = (*ACTION_KEYS[:18], *(f"{side}_{joint}.pos" for side in ("l", "r") for joint in joints))
    np.testing.assert_array_equal(observation["state"], [raw[key] for key in keys])
    np.testing.assert_array_equal([command[key] for key in keys], chunk[0])
    robot.send_action.assert_called_once()
    robot.disconnect.assert_called_once()
    policy.disconnect.assert_called_once()

    # An invalid index abduction at the end must stop the entire chunk before dispatch.
    robot.reset_mock()
    chunk[-1, 23] = -1.0
    with pytest.raises(ValueError, match=r"step=49, l_index_finger_mcp_abd\.pos=-1"):
        entry.main(args)
    robot.send_action.assert_not_called()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("runtime_hz", 0),
        ("runtime_hz", float("nan")),
        ("action_horizon", 51),
        ("max_episode_steps", 0),
        ("action_layout", "unknown"),
    ],
)
def test_invalid_settings(field, value):
    with pytest.raises(ValueError, match=field):
        dataclasses.replace(Args(robot_recipe="block-sort"), **{field: value}).validate()


@pytest.mark.parametrize(
    ("config", "layout"),
    [
        ("pi05_base_bi_tianji_wuji_stamp_card_1120_h200", "block-sort"),
        ("pi05_base_bi_tianji_wuji_stamp_card_1216_h200", "block-sort"),
        ("pi05_base_bi_tianji_wuji_stamp_card_1221_h200", "block-sort"),
        (entry.TRAIN_CONFIG, "stamp-card"),
    ],
)
def test_known_policy_rejects_wrong_joint_layout_before_hardware(config, layout):
    with pytest.raises(ValueError, match="requires action_layout"):
        entry.main(Args(robot_recipe="stamp-card", expected_config=config, action_layout=layout))


@pytest.mark.parametrize("name", ["block-sort", "stamp-card"])
def test_recipe_against_installed_hardware_schema(name):
    pytest.importorskip("lerobot.robots.tianji_arm_wuji")
    config = recipe.load_robot_config(name)
    # Driver ordering may differ; observation and command conversion use names.
    assert set(config.wuji.action_keys) == set(ACTION_KEYS[18:])
    assert not config.go_home_on_connect
    assert not config.wuji.return_to_zero_on_disconnect
    assert all(not camera.use_depth for camera in config.cameras.values())


def test_main_cleans_partial_connection_and_rejects_wrong_server(monkeypatch, tmp_path):
    robot = fake_robot()
    robot.connect.side_effect = RuntimeError("second hand failed")
    monkeypatch.setitem(sys.modules, "lerobot.robots.tianji_arm_wuji", SimpleNamespace(TianjiArmWuji=lambda _: robot))
    monkeypatch.setattr(recipe, "load_robot_config", lambda _: SimpleNamespace(command_timeout_s=0.5))
    policy = Mock(get_server_metadata=Mock(return_value={"config": entry.TRAIN_CONFIG}))
    monkeypatch.setitem(
        sys.modules, "xense_client.websocket_client_policy", SimpleNamespace(WebsocketClientPolicy=lambda **_: policy)
    )
    args = Args(robot_recipe="block-sort", log_file=str(tmp_path / "test.log"))
    with pytest.raises(RuntimeError, match="second hand"):
        entry.main(args)
    robot.disconnect.assert_called_once()
    policy.disconnect.assert_called_once()
    robot.reset_mock()
    policy.reset_mock()
    policy.get_server_metadata.return_value = {"config": "flexiv"}
    with pytest.raises(ValueError, match="Wrong policy"):
        entry.main(args)
    robot.connect.assert_not_called()
    policy.disconnect.assert_called_once()
