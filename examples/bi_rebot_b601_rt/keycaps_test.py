"""Check the platform 09 keycaps preset without a policy server or hardware."""

import pytest
import yaml

pytest.importorskip("lerobot.robots.bi_rebot_b601_rt", reason="Rebot client configs not installed")

from examples.bi_rebot_b601_rt import main
from examples.bi_rebot_b601_rt import recipe
import examples.run_config as run_config

RUN_ARGS = ("--args.run", "assemble-keycaps-rtc")


@pytest.fixture
def args():
    return run_config.cli(main.main, main.Args, main.RUNS_DIR, list(RUN_ARGS))


@pytest.fixture
def config(args):
    robot = recipe.load_robot_config(
        args.robot_recipe, enable_tactile=args.enable_tactile, reset_on_exit=args.reset_on_exit
    )
    recipe.validate_robot_config(robot, go_to_start=args.go_to_start)
    return robot


def test_keycaps_rtc_preset(args):
    main.validate_args(args)
    assert args.robot_recipe == "dm-taccap00-09-keycaps"
    assert args.host == "localhost"
    assert args.port == 8000
    assert args.task is None
    assert args.runtime_hz == 30.0
    assert args.action_hz == 0.0
    assert args.rtc_enabled
    assert args.execution_horizon == 50
    assert args.action_queue_size_to_get_new_actions == 20
    assert args.default_delay == 4
    assert args.delay_margin == 2
    assert args.blend_steps == 0
    assert not args.enable_tactile
    assert args.go_to_start


def test_keycaps_cli_host_override():
    args = run_config.cli(main.main, main.Args, main.RUNS_DIR, [*RUN_ARGS, "--args.host", "policy.example"])
    assert args.host == "policy.example"
    assert args.robot_recipe == "dm-taccap00-09-keycaps"
    assert args.rtc_enabled
    assert args.task is None


def test_keycaps_head_camera_and_exit_reset(config):
    assert config.id == "bi_rebot_dm_taccap00_09"
    assert config.reset_on_exit
    assert set(config.cameras) == {"head"}
    head = config.cameras["head"]
    assert head.type == "intelrealsense"
    assert head.serial_number_or_name == "021422060263"
    assert head.fps == 30
    assert (head.width, head.height) == (640, 480)
    assert head.warmup_s == 1
    assert not head.use_depth


@pytest.mark.parametrize(
    ("side", "channel"),
    [
        ("left", "/dev/serial/by-path/pci-0000:80:14.0-usb-0:1.2:1.0"),
        ("right", "/dev/serial/by-path/pci-0000:80:14.0-usb-0:1.1:1.0"),
    ],
)
def test_keycaps_arm_and_gripper(args, config, side, channel):
    arm = getattr(config, f"{side}_arm_config")
    assert arm.channel == channel
    assert arm.motor_family == "dm"
    assert arm.dm_serial_baud == 921600
    assert arm.control_mode == "mit"
    assert arm.motor_configs == [{"kp": 120.0, "kd": 5.0}] * 3 + [{"kp": 18.0, "kd": 2.0}] * 3 + [{}]
    assert arm.urdf_path is None
    assert arm.default_urdf == "DM_TacCap00/urdf/rebot_b601_dm_taccap_v1_gripper.urdf"
    assert arm.end_frame == "taccap_eef_link"
    assert arm.reset_position_rad == [0, -0.8, -0.8, 0.5, 0, 0]
    assert arm.reset_joint_speed == 0.5
    assert arm.reset_tolerance_rad == 0.06
    assert arm.exit_reset_tolerance_rad == 0.03
    assert arm.interpolate_cartesian_targets
    assert arm.coordinate_cartesian_speed
    assert arm.max_cartesian_linear_speed == 1.0
    assert arm.max_cartesian_angular_speed == 6.28
    assert not arm.mit_velocity_feedforward
    assert arm.max_joint_speeds == [1.5] * 6
    assert not arm.trace_joint_tracking
    assert arm.trace_joint_tracking_hz == 2.0
    assert arm.gravity_compensation_scale == 1.0
    assert arm.gravity_torque_limits_nm == [1.0, 22.0, 12.0, 4.0, 2.0, 1.0]
    assert arm.gravity_slew_rate_nm_s == 5.0
    assert arm.gravity_vector == [0.0, 0.0, -9.80665]
    assert arm.gravity_use_joint_offsets
    assert not arm.use_joint_observation
    assert not arm.cameras
    assert not arm.has_gripper

    gripper = arm.gripper
    assert gripper is not None
    assert gripper.type == "taccap_follower"
    assert gripper.side == side
    assert gripper.controller == "force_position"
    assert gripper.motor_stream_hz == 100
    assert not gripper.print_status
    assert gripper.status_print_hz == 5.0
    assert gripper.close_speed_radps == 3.0
    assert gripper.status_timeout_ms == 350
    assert gripper.auto_discover_cameras
    assert not gripper.undistort_wrist
    assert gripper.require_calibrated
    assert gripper.init_open
    assert not gripper.enable_tactile

    # Check the recipe setting separately because the inference loader overwrites it.
    raw = yaml.safe_load(recipe.resolve_recipe_path(args.robot_recipe).read_text())
    assert raw["robot"][f"{side}_arm_config"]["gripper"]["enable_tactile"] is False
