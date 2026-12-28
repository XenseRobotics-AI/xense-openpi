"""Offline contract and lifecycle checks for the Tianji/Wuji client; these tests never connect hardware."""

from concurrent.futures import Future
from concurrent.futures import wait
import dataclasses
from importlib.util import find_spec
import sys
from threading import Event
from threading import Thread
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
from examples.bi_tianji_wuji.schema import STAMP_CARD_ACTION_KEYS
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
            "--args.no-rtc-enabled",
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


@pytest.mark.parametrize("keys", [ACTION_KEYS, STAMP_CARD_ACTION_KEYS])
def test_finger_margin_clips_both_ends_without_changing_raw_chunk(keys):
    guard = safety.ChunkLimits(keys)
    limits = safety.load_finger_limits()
    bounds = np.array([limits[key.removesuffix(".pos")] for key in keys[18:]])
    chunk = valid_chunk(3)
    chunk[0, 18:] = bounds[:, 0] - 0.05
    chunk[1, 18:] = bounds[:, 1] + 0.05
    chunk[2, 18:] = bounds.mean(axis=1)
    original = chunk.copy()
    expected = chunk.copy()
    expected[:2, 18:] = bounds.T
    np.testing.assert_array_equal(guard.validate(chunk), expected)
    np.testing.assert_array_equal(chunk, original)


@pytest.mark.parametrize(("endpoint", "offset"), [(0, -0.0501), (1, 0.0501)])
def test_finger_overshoot_beyond_margin_rejects_whole_chunk(endpoint, offset):
    robot = fake_robot()
    env = TianjiWujiEnvironment(robot, dry_run=False)
    chunk = valid_chunk()
    chunk[:, 18:] = 0
    chunk[-1, -1] = safety.load_finger_limits()["r_thumb_ip"][endpoint] + offset
    policy = Mock(infer=Mock(return_value={"actions": chunk}))
    with pytest.raises(ValueError, match=r"step=49, r_thumb_ip\.pos=.*allowed=.*URDF="):
        run_episode(env, policy, Args(robot_recipe="block-sort", action_horizon=1, max_episode_steps=1))
    robot.send_action.assert_not_called()


def test_rtc_clips_overshoot_without_masking_frozen_prefix_mismatch(monkeypatch):
    limits = safety.load_finger_limits()
    limits["l_index_finger_pip"] = (-1.047, 2.094)
    monkeypatch.setattr(safety, "load_finger_limits", lambda: limits)
    env = TianjiWujiEnvironment(fake_robot(), dry_run=False, action_layout="stamp-card")
    chunk = valid_chunk()
    chunk[:, 18:] = 0
    pip = STAMP_CARD_ACTION_KEYS.index("l_index_finger_pip.pos")
    chunk[17, pip] = 2.09649
    policy = entry._ValidatedRTCPolicy(env, Mock(infer=Mock(return_value={"actions": chunk})))
    result = policy.infer({}, prev_chunk_left_over=None, inference_delay=0, execution_horizon=50)
    assert result["actions"][17, pip] == np.float32(2.094)

    prefix = result["actions"][17:18]
    chunk[0] = chunk[17]
    with pytest.raises(ValueError, match="frozen action prefix"):
        policy.infer({}, prev_chunk_left_over=prefix, inference_delay=1, execution_horizon=50)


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
def test_recipe_or_run_and_cli_override(name):
    selector = "--args.robot-recipe" if name == "block-sort" else "--args.run"
    args = run_config.cli(
        lambda args: args,
        Args,
        RUNS_DIR,
        [selector, name, "--args.host", "server", "--args.max-episode-steps", "7"],
    )
    args.validate()
    assert args.host == "server"
    assert args.max_episode_steps == 7
    assert args.dry_run == (name == "dry-run")
    assert args.rtc_enabled == (name == "stamp-card")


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
    assert args.expected_config == "pi05_base_bi_tianji_wuji_stamp_card_1228_h200"
    assert entry.TRAIN_CONFIG_LAYOUTS[args.expected_config] == args.action_layout
    config_path = RUNS_DIR.parents[2] / "configs" / "_examples" / f"{args.expected_config}.yaml"
    config = yaml.safe_load(config_path.read_text())
    assert config["model"]["enable_training_time_rtc"] is True
    assert config["model"]["action_horizon"] == args.execution_horizon
    assert config["data"]["default_prompt"] == args.task
    assert args.action_layout == args.robot_recipe == "stamp-card"
    assert args.task == "Take out the card paper, stamp it, and hand it over"
    assert (args.runtime_hz, args.action_horizon) == (30, 50)
    assert args.max_episode_steps == Args().max_episode_steps
    assert (args.execution_horizon, args.action_queue_size_to_get_new_actions) == (50, 20)
    assert (args.default_delay, args.delay_margin, args.blend_steps) == (4, 2, 0)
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
    args = dataclasses.replace(args, rtc_enabled=False, max_episode_steps=1, log_file=str(tmp_path / "stamp.log"))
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
        ("pi05_base_bi_tianji_wuji_stamp_card_1228_h200", "block-sort"),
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


def test_incompatible_rtc_broker_rejected_before_connect(monkeypatch, tmp_path):
    from xense_client import rtc_action_chunk_broker

    class LegacyBroker:
        def __init__(self, policy):
            self.policy = policy

    monkeypatch.setattr(rtc_action_chunk_broker, "RTCActionChunkBroker", LegacyBroker)
    monkeypatch.setitem(sys.modules, "lerobot.robots.tianji_arm_wuji", None)
    monkeypatch.setitem(sys.modules, "xense_client.websocket_client_policy", None)
    args = run_config.load_defaults(Args, RUNS_DIR, ["--args.run", "stamp-card"])
    with pytest.raises(RuntimeError, match="missing fail_fast"):
        entry.main(dataclasses.replace(args, log_file=str(tmp_path / "startup.log")))


def test_stamp_card_dry_run_uses_same_rtc_policy_without_motion():
    live = run_config.load_defaults(Args, RUNS_DIR, ["--args.run", "stamp-card"])
    dry = run_config.cli(entry.main, Args, RUNS_DIR, ["--args.run", "stamp-card-dry-run"])
    dry.validate()
    assert not live.dry_run
    assert live.reset_on_start
    assert dry == dataclasses.replace(
        live,
        run="stamp-card-dry-run",
        dry_run=True,
        reset_on_start=False,
        inference_timeout_s=60,
        max_episode_steps=100,
        log_file="logs/bi_tianji_wuji_stamp_card_dry_run.log",
    )


def test_stamp_card_enables_rtc_and_cli_can_disable_it():
    argv = ["--args.run", "stamp-card"]
    defaults = run_config.load_defaults(Args, RUNS_DIR, argv)
    assert defaults.rtc_enabled is True
    assert defaults.max_inference_delay == 9
    args = run_config.cli(entry.main, Args, RUNS_DIR, [*argv, "--args.no-rtc-enabled"])
    args.validate()
    assert args.rtc_enabled is False


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rtc_enabled", "false"),
        ("execution_horizon", 51),
        ("action_queue_size_to_get_new_actions", 50),
        ("default_delay", 21),
        ("delay_margin", -1),
        ("blend_steps", True),
        ("max_inference_delay", -1),
        ("max_inference_delay", True),
        ("max_inference_delay", 9.5),
        ("max_inference_delay", 0),
        ("max_inference_delay", 3),
        ("max_inference_delay", 50),
    ],
)
def test_invalid_rtc_settings_fail_before_connect(field, value):
    args = run_config.load_defaults(Args, RUNS_DIR, ["--args.run", "stamp-card"])
    with pytest.raises(ValueError, match=field):
        entry.main(dataclasses.replace(args, **{field: value}))


@pytest.fixture
def rtc_calls(monkeypatch):
    from xense_client.rtc_action_chunk_broker import RTCActionChunkBroker

    calls = SimpleNamespace(brokers=[], warmup=[], infer=[], stopped=[])
    warmup = RTCActionChunkBroker.warmup
    infer = RTCActionChunkBroker.infer
    stop = RTCActionChunkBroker.stop

    def record_warmup(broker, obs):
        calls.brokers.append(broker)
        calls.warmup.append(obs["state"].copy())
        return warmup(broker, obs)

    def record_infer(broker, obs):
        calls.infer.append(obs["state"].copy())
        return infer(broker, obs)

    def record_stop(broker):
        stop(broker)
        calls.stopped.append(broker)

    monkeypatch.setattr(RTCActionChunkBroker, "warmup", record_warmup)
    monkeypatch.setattr(RTCActionChunkBroker, "infer", record_infer)
    monkeypatch.setattr(RTCActionChunkBroker, "stop", record_stop)
    yield calls
    for broker in calls.brokers:
        if broker not in calls.stopped:
            run_rtc_bounded(stop, broker)


def run_rtc_bounded(run, *args):
    # Keep pytest bounded even if an RTC startup error leaves a broker waiter blocked.
    result = Future()

    def execute():
        try:
            result.set_result(run(*args))
        except BaseException as error:
            result.set_exception(error)

    Thread(target=execute, daemon=True).start()
    done, _ = wait([result], timeout=4)
    assert result in done, "RTC operation did not finish within four seconds"
    result.result()


def rtc_chunk(start):
    actions = valid_chunk()
    actions[:, 0] = start + np.arange(len(actions)) / 100
    actions[:, 18:] = np.arange(40) / 1000
    return actions


def echo_rtc_prefix(chunk, prefix, delay):
    actions = chunk.copy()
    if prefix is not None and len(prefix):
        actions[:delay] = prefix[:delay]
    return actions


def rtc_args(**overrides):
    args = run_config.load_defaults(Args, RUNS_DIR, ["--args.run", "stamp-card"])
    return dataclasses.replace(
        args, action_queue_size_to_get_new_actions=2, default_delay=1, delay_margin=1, **overrides
    )


def test_rtc_new_episode_after_interrupt_starts_with_an_empty_queue(rtc_calls):
    args = rtc_args(runtime_hz=120, max_episode_steps=1, continuous=True)
    env = Mock()
    env.get_observation.return_value = {"state": np.zeros(58)}
    env.validate_chunk.side_effect = safety.ChunkLimits(STAMP_CARD_ACTION_KEYS).validate
    env.apply_action.side_effect = [None, KeyboardInterrupt(), None]
    policy = Mock()
    policy.infer.side_effect = [{"actions": rtc_chunk(start)} for start in (0.1, 0.1, 0.3, 0.3)]
    with pytest.raises(KeyboardInterrupt):
        run_rtc_bounded(run_episode, env, policy, args)
    assert env.hold.call_count == 2
    run_rtc_bounded(run_episode, env, policy, dataclasses.replace(args, continuous=False))
    assert len(rtc_calls.brokers) == 2
    assert rtc_calls.brokers[0] is not rtc_calls.brokers[1]
    assert rtc_calls.stopped == rtc_calls.brokers
    assert policy.infer.call_args_list[2].kwargs["prev_chunk_left_over"] is None
    np.testing.assert_array_equal(env.apply_action.call_args.args[0], rtc_chunk(0.3)[0])


def test_rtc_warmup_and_absolute_prefix_with_fresh_observations_across_refill(monkeypatch, rtc_calls):
    from xense_client.action_queue import ActionQueue

    args = rtc_args(runtime_hz=120, max_episode_steps=53, max_inference_delay=1)
    priming, initial, refill = (rtc_chunk(start) for start in (0.1, 0.6, 1.1))
    refill_requested = Event()
    action_during_refill = Event()
    refill_merged = Event()
    reads, applied, holds, requests = [], [], [], []
    env = Mock()
    env.validate_chunk.side_effect = safety.ChunkLimits(STAMP_CARD_ACTION_KEYS).validate
    merge = ActionQueue.merge

    def signal_after_merge(queue, *args, **kwargs):
        merge(queue, *args, **kwargs)
        if action_during_refill.is_set():
            refill_merged.set()

    monkeypatch.setattr(ActionQueue, "merge", signal_after_merge)

    def observe(prompt):
        assert prompt == args.task
        assert len(reads) <= len(applied) + 1
        if len(applied) == 48:
            assert refill_requested.wait(timeout=2), "RTC did not request a refill before exhausting the queue"
        if len(applied) == 49:
            assert refill_merged.wait(timeout=2), "RTC did not merge the refill after executing an old action"
        state = valid_chunk(1)[0]
        state[0] = 100 + len(reads)
        reads.append(state)
        return {"state": state, "prompt": prompt}

    def infer(obs, *, prev_chunk_left_over, inference_delay, **_):
        prefix = None if prev_chunk_left_over is None else prev_chunk_left_over.copy()
        requests.append((obs["state"].copy(), prefix, inference_delay, len(applied)))
        if len(requests) == 3:
            refill_requested.set()
            assert action_during_refill.wait(timeout=2), "RTC stopped consuming while inference was in flight"
        chunk = (priming, initial, refill)[len(requests) - 1]
        return {"actions": echo_rtc_prefix(chunk, prefix, inference_delay)}

    def apply(action):
        applied.append(action.copy())
        if len(applied) == 49:
            action_during_refill.set()

    env.get_observation.side_effect = observe
    env.apply_action.side_effect = apply
    env.hold.side_effect = lambda: holds.append(len(applied))
    policy = Mock(infer=infer)
    run_rtc_bounded(run_episode, env, policy, args)

    policy.reset.assert_called_once()
    env.reset.assert_called_once()
    assert len(rtc_calls.brokers) == 1
    assert rtc_calls.stopped == rtc_calls.brokers
    np.testing.assert_array_equal(rtc_calls.warmup, reads[:1])
    np.testing.assert_array_equal(rtc_calls.infer, reads[1:])
    assert len(rtc_calls.infer) == len(applied) == args.max_episode_steps
    assert holds[-1] == len(applied)
    assert set(holds) <= {0, len(applied)}
    assert len(requests) == 3
    assert requests[0][1] is None
    assert requests[0][2] == requests[1][2] == args.default_delay
    assert requests[0][3] == requests[1][3] == 0
    np.testing.assert_array_equal([request[0] for request in requests[:2]], [reads[0], reads[0]])
    np.testing.assert_array_equal(requests[1][1], priming[:2])
    np.testing.assert_array_equal(applied[0], priming[0])
    refill_state, prefix, delay, applied_count = requests[2]
    assert delay == args.max_inference_delay == 1
    assert 0 < applied_count <= 48
    assert refill_state[0] > reads[0][0]
    np.testing.assert_array_equal(prefix, initial[-2:])
    np.testing.assert_array_equal(applied, np.concatenate([priming[:1], initial[1:49], refill[1:5]]))


@pytest.mark.parametrize(
    ("scenario", "during_refill"),
    [
        ("dry-run", False),
        ("prefix-mismatch", False),
        ("short", False),
        ("invalid-tail", False),
        ("timeout", False),
        ("invalid-tail", True),
        ("timeout", True),
        ("delay-overrun", True),
    ],
)
def test_rtc_main_dry_run_and_failure_cleanup(monkeypatch, tmp_path, rtc_calls, scenario, during_refill):
    args = rtc_args(
        dry_run=scenario == "dry-run",
        runtime_hz=120,
        max_episode_steps=53 if during_refill else 1,
        log_file=str(tmp_path / "rtc.log"),
    )
    robot = fake_robot()
    if scenario == "delay-overrun":
        args = dataclasses.replace(
            args, action_queue_size_to_get_new_actions=3, max_inference_delay=1, max_episode_steps=49
        )
        refill_requested = Event()
        final_action_sent = Event()

        def send_final_actions(_):
            if robot.send_action.call_count == 47:
                assert refill_requested.wait(timeout=2)
            if robot.send_action.call_count == args.max_episode_steps:
                final_action_sent.set()
                assert rtc_calls.brokers[0]._stop_event.wait(timeout=2)

        robot.send_action.side_effect = send_final_actions

    priming = rtc_chunk(0.1)
    initial = rtc_chunk(0.6)
    bad_chunk = rtc_chunk(1.1)
    bad_chunk[-1, 23] = 35
    outcomes = [priming, initial] if during_refill else [priming]
    outcomes.append(bad_chunk if scenario == "invalid-tail" else initial)

    def infer(obs, *, prev_chunk_left_over=None, inference_delay=0, **_):
        index = policy.infer.call_count - 1
        final_request = index == len(outcomes) - 1
        if final_request and scenario == "timeout":
            raise TimeoutError("policy receive timed out")
        if final_request and scenario == "delay-overrun":
            refill_requested.set()
            assert final_action_sent.wait(timeout=2)
        actions = echo_rtc_prefix(outcomes[index], prev_chunk_left_over, inference_delay)
        if final_request and scenario == "prefix-mismatch":
            actions[0, 0] += 0.25
        if final_request and scenario == "short":
            actions = actions[:-1]
        return {"actions": actions}

    policy = Mock(
        get_server_metadata=Mock(return_value={"config": args.expected_config}),
        infer=Mock(side_effect=infer),
    )

    def disconnect_policy():
        assert len(rtc_calls.stopped) == 1

    policy.disconnect.side_effect = disconnect_policy
    monkeypatch.setitem(sys.modules, "lerobot.robots.tianji_arm_wuji", SimpleNamespace(TianjiArmWuji=lambda _: robot))
    monkeypatch.setattr(recipe, "load_robot_config", lambda _: SimpleNamespace(command_timeout_s=0.5))
    monkeypatch.setitem(
        sys.modules, "xense_client.websocket_client_policy", SimpleNamespace(WebsocketClientPolicy=lambda **_: policy)
    )

    if scenario == "dry-run":
        run_rtc_bounded(entry.main, args)
        assert len(rtc_calls.infer) == 1
        robot.start_reset_to_initial_position.assert_not_called()
        robot.cancel.assert_not_called()
    else:
        error, message = {
            "timeout": (TimeoutError, "policy receive timed out"),
            "invalid-tail": (ValueError, r"step=49, l_index_finger_mcp_abd\.pos=35"),
            "prefix-mismatch": ((ValueError, RuntimeError), r"(?i)prefix"),
            "short": (ValueError, r"\(49, 58\)"),
            "delay-overrun": (RuntimeError, "Actual delay of 2 exceeds the frozen prefix length of 1"),
        }[scenario]
        with pytest.raises(error, match=message):
            run_rtc_bounded(entry.main, args)
        robot.cancel.assert_called()

    assert len(rtc_calls.warmup) == len(rtc_calls.brokers) == 1
    assert rtc_calls.stopped == rtc_calls.brokers
    assert policy.infer.call_count == len(outcomes)
    if during_refill:
        sent = [[call.args[0][key] for key in STAMP_CARD_ACTION_KEYS] for call in robot.send_action.call_args_list]
        assert 0 < len(sent) <= len(initial)
        accepted = np.concatenate([priming[:1], initial[1:]])
        np.testing.assert_array_equal(sent, accepted[: len(sent)])
    else:
        robot.send_action.assert_not_called()
    robot.disconnect.assert_called_once()
    policy.disconnect.assert_called_once()
