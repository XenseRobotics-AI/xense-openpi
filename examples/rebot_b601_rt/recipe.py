"""Load a single-arm Rebot config from an inference, record, or teleop recipe."""

import dataclasses
from pathlib import Path

import draccus
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.cameras.xense.configuration_xense import XenseTactileCameraConfig  # noqa: F401
from lerobot.robots.config import RobotConfig
from lerobot.robots.rebot_b601_rt.config_rebot_b601_rt import RebotB601RTConfig
from lerobot.utils.robot_utils import get_logger
import yaml

import examples.run_config as run_config

RECIPES_DIR = Path(__file__).parent / "recipes"
logger = get_logger("RebotRecipe")


def resolve_recipe_path(recipe: str | Path) -> Path:
    return run_config.resolve_path(RECIPES_DIR, recipe, kind="robot recipe")


def validate_robot_config(config: RebotB601RTConfig, *, go_to_start: bool = True) -> None:
    """Reject an incompatible state/action layout before connecting to hardware."""
    if config.use_joint_observation:
        raise ValueError("use_joint_observation must be false for the 10D Cartesian policy")
    if config.gripper is None and not config.has_gripper:
        raise ValueError("a gripper is required for the 10D policy")
    if go_to_start and config.reset_position_rad is None:
        raise ValueError("reset_position_rad is required when go_to_start is true")


def load_robot_config(
    recipe: str | Path,
    *,
    enable_tactile: bool = False,
    max_lin_speed: float | None = None,
    max_ang_speed: float | None = None,
    reset_on_exit: bool | None = None,
) -> RebotB601RTConfig:
    path = resolve_recipe_path(recipe).resolve()
    raw = yaml.safe_load(path.read_text())
    block = raw.get("robot") if isinstance(raw, dict) else None
    if not isinstance(block, dict) or block.get("type") != "rebot_b601_rt":
        raise ValueError(f"{path} must contain a robot block with type: rebot_b601_rt")

    if block.get("urdf_path"):
        urdf = Path(block["urdf_path"]).expanduser()
        candidates = [urdf] if urdf.is_absolute() else [parent / urdf for parent in path.parents]
        resolved = next((candidate for candidate in candidates if candidate.is_file()), None)
        if resolved is None:
            raise FileNotFoundError(f"URDF {urdf} not found relative to {path} or its ancestors")
        block["urdf_path"] = str(resolved.resolve())

    config = draccus.decode(RobotConfig, block)
    if not isinstance(config, RebotB601RTConfig):
        raise TypeError(f"Expected RebotB601RTConfig, got {type(config).__name__}")
    overrides = {}
    for name, value in (
        ("max_cartesian_linear_speed", max_lin_speed),
        ("max_cartesian_angular_speed", max_ang_speed),
    ):
        if value is not None:
            logger.info(f"{name}: {getattr(config, name)} -> {value}")
            overrides[name] = value
    if config.gripper is not None:
        logger.info(f"gripper.enable_tactile: {config.gripper.enable_tactile} -> {enable_tactile}")
        overrides["gripper"] = dataclasses.replace(config.gripper, enable_tactile=enable_tactile)
    if reset_on_exit is not None:
        overrides["reset_on_exit"] = reset_on_exit
    return dataclasses.replace(config, **overrides)
