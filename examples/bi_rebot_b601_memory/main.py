#!/usr/bin/env python
"""BiRebot B601 RT inference with StreamPI memory."""

from dataclasses import dataclass
import math
import os
from pathlib import Path
import signal
import threading

from lerobot.utils.robot_utils import get_logger
from xense_client import websocket_client_policy
from xense_client.runtime import runtime as runtime_lib
from xense_client.runtime.agents.policy_agent import PolicyAgent

from examples.bi_rebot_b601_memory.memory_broker import RollingActionChunkBroker
from examples.bi_rebot_b601_rt import recipe
from examples.bi_rebot_b601_rt.env import BiRebotB601RTEnvironment
import examples.run_config as run_config

logger = get_logger("BiRebotB601MemoryMain")
RUNS_DIR = Path(__file__).parent / "runs"
# Memory protocol the broker is written against (see openpi.policies.policy_config).
MEMORY_FORMAT = "sliding-v2"


@dataclass
class Args:
    # Run YAML name or path; CLI flags override its settings.
    run: str | None = None
    # Bench name from the shared B601 recipes, or an upstream teleop/record YAML path.
    robot_recipe: str | None = None
    # Policy server hostname/IP.
    host: str = "localhost"
    # Policy server WebSocket port.
    port: int = 8000
    # None uses the checkpoint config's default prompt.
    task: str | None = None
    # Move to the recorded start joint poses on connect and between episodes.
    go_to_start: bool = True
    # None preserves the recipe's return-to-zero setting on disconnect.
    reset_on_exit: bool | None = None
    # Enable tactile camera capture on both external grippers.
    enable_tactile: bool = False
    # Override both arms' Cartesian speed caps (m/s); None preserves the recipe.
    max_lin_speed: float | None = None
    # Override both arms' angular speed caps (rad/s); None preserves the recipe.
    max_ang_speed: float | None = None
    # Driver observation key for the head image.
    head_camera: str = "head"
    # Driver observation key for the left wrist image.
    left_wrist_camera: str = "left_left_wrist"
    # Driver observation key for the right wrist image.
    right_wrist_camera: str = "right_right_wrist"
    # Policy input image height in pixels.
    render_height: int = 224
    # Policy input image width in pixels.
    render_width: int = 224
    # Dataset recording rate is 30 Hz; the native controller interpolates at 100 Hz.
    runtime_hz: float = 30.0
    # Number of episodes to execute.
    num_episodes: int = 1
    # Per-episode step limit; 0 runs until interrupted.
    max_episode_steps: int = 1000000
    # Connects the robot and honors startup/exit resets, but sends no policy actions.
    dry_run: bool = False
    # Number of actions executed between inference calls; must match training hist_interval.
    replan_steps: int = 5
    # Configured model chunk length, used to validate the replan window.
    action_horizon: int = 50


def validate_args(args: Args) -> None:
    if not math.isfinite(args.runtime_hz) or args.runtime_hz <= 0:
        raise ValueError("runtime_hz must be finite and positive")
    for name in ("num_episodes", "action_horizon", "replan_steps", "render_height", "render_width"):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive")
    if args.replan_steps > args.action_horizon:
        raise ValueError("replan_steps must not exceed action_horizon")
    if args.max_episode_steps < 0:
        raise ValueError("max_episode_steps must be nonnegative")


def validate_server_memory(metadata: dict, replan_steps: int) -> None:
    memory = metadata.get("memory")
    if not isinstance(memory, dict):
        raise ValueError("Server metadata is missing the memory configuration")
    # Other formats reset the sliding window on their own schedule, which would
    # desynchronize the server's episode from the broker's step counter.
    memory_format = memory.get("format")
    if memory_format != MEMORY_FORMAT:
        raise ValueError(f"Server memory format must be {MEMORY_FORMAT!r}, got {memory_format!r}")
    hist_horizon = memory.get("hist_horizon")
    if type(hist_horizon) is not int or hist_horizon < 1:
        raise ValueError(f"Server memory hist_horizon must be a positive integer, got {hist_horizon!r}")
    hist_interval = memory.get("hist_interval")
    if type(hist_interval) is not int or hist_interval != replan_steps:
        raise ValueError(f"Server memory hist_interval ({hist_interval!r}) must match replan_steps ({replan_steps})")
    memory_history = memory.get("memory_history")
    if type(memory_history) is not int or memory_history < 0:
        raise ValueError(f"Server memory memory_history must be a non-negative integer, got {memory_history!r}")


def main(args: Args) -> None:
    validate_args(args)
    logger.info(run_config.describe(args, Args, RUNS_DIR))
    if args.robot_recipe is None:
        raise SystemExit("Select a bench with --args.robot-recipe <name/path> or --args.run <name>.")
    config = recipe.load_robot_config(
        args.robot_recipe,
        enable_tactile=args.enable_tactile,
        max_lin_speed=args.max_lin_speed,
        max_ang_speed=args.max_ang_speed,
        reset_on_exit=args.reset_on_exit,
    )
    recipe.validate_robot_config(config, go_to_start=args.go_to_start)
    logger.info(f"Robot recipe: {recipe.resolve_recipe_path(args.robot_recipe)}")
    ws = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
    environment = None
    previous_handler = None
    try:
        metadata = ws.get_server_metadata()
        logger.info(f"Server metadata: {metadata}")
        validate_server_memory(metadata, args.replan_steps)
        broker = RollingActionChunkBroker(ws, replan_steps=args.replan_steps, action_horizon=args.action_horizon)
        environment = BiRebotB601RTEnvironment(
            config,
            go_to_start=args.go_to_start,
            render_height=args.render_height,
            render_width=args.render_width,
            camera_map={
                "head": args.head_camera,
                "left_wrist": args.left_wrist_camera,
                "right_wrist": args.right_wrist_camera,
            },
            prompt=args.task,
            dry_run=args.dry_run,
        )
        runtime = runtime_lib.Runtime(
            environment=environment,
            agent=PolicyAgent(broker),
            subscribers=[],
            max_hz=args.runtime_hz,
            num_episodes=args.num_episodes,
            max_episode_steps=args.max_episode_steps,
        )
        stopping = threading.Event()

        def signal_handler(sig, frame):
            if stopping.is_set():
                logger.warning("Second Ctrl+C: forcing exit before cleanup completes")
                os._exit(1)
            stopping.set()
            environment.request_stop()
            runtime.request_stop()
            logger.info("Stopping inference; press Ctrl+C again to force exit")

        previous_handler = signal.signal(signal.SIGINT, signal_handler)
        if not stopping.is_set():
            runtime.run()
            environment.raise_if_failed()
    finally:
        try:
            if environment is not None:
                environment.request_stop()
            # The websocket client has no public close API.
            ws._ws.close()
        finally:
            try:
                if environment is not None:
                    environment.disconnect()
            finally:
                if previous_handler is not None:
                    signal.signal(signal.SIGINT, previous_handler)


if __name__ == "__main__":
    main(run_config.cli(main, Args, RUNS_DIR))
