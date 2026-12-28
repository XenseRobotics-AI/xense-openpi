"""Run a Tianji/Wuji checkpoint on the robot host.

Ported from TacXense's real-robot-verified ``examples/bi_tianji_wuji`` client.
Run files select the policy config, task and dataset field order. See README.md.
"""

# Hardware imports stay lazy so --help works offline.

from dataclasses import dataclass
import inspect
import logging
import math
from pathlib import Path
import sys
import time
from typing import Literal

import numpy as np

from examples import run_config
from examples.bi_tianji_wuji.schema import get_action_keys

logger = logging.getLogger(__name__)
RUNS_DIR = Path(__file__).parent / "runs"
TRAIN_CONFIG = "pi05_base_bi_tianji_wuji_block_sort_0925_h100"
TRAIN_CONFIG_LAYOUTS = {
    TRAIN_CONFIG: "block-sort",
    "pi05_base_bi_tianji_wuji_stamp_card_1120_h200": "stamp-card",
    "pi05_base_bi_tianji_wuji_stamp_card_1216_h200": "stamp-card",
    "pi05_base_bi_tianji_wuji_stamp_card_1221_h200": "stamp-card",
    "pi05_base_bi_tianji_wuji_stamp_card_1228_h200": "stamp-card",
}


@dataclass
class Args:
    run: str | None = None
    robot_recipe: str | None = None
    host: str = "localhost"
    port: int = 8000
    expected_config: str = TRAIN_CONFIG
    action_layout: Literal["block-sort", "stamp-card"] = "block-sort"
    task: str = "Sort and place the blocks on the tabletop."
    dry_run: bool = False
    runtime_hz: float = 30.0
    action_horizon: int = 50
    """Number of actions to execute per chunk in synchronous mode."""
    num_episodes: int = 1
    max_episode_steps: int = 1000000
    continuous: bool = False
    """Keep the current episode running until interrupted, ignoring max_episode_steps."""
    reset_on_start: bool = True
    reset_timeout_s: float = 15.0
    inference_timeout_s: float = 10.0
    render_size: int = 224
    log_file: str = "logs/bi_tianji_wuji.log"
    rtc_enabled: bool = False
    action_queue_size_to_get_new_actions: int = 20
    execution_horizon: int = 50
    blend_steps: int = 0
    default_delay: int = 4
    delay_margin: int = 2
    max_inference_delay: int | None = 9

    def validate(self) -> None:
        if not self.robot_recipe:
            raise ValueError("Pass --args.robot-recipe or a run YAML containing robot_recipe")
        get_action_keys(self.action_layout)
        expected_layout = TRAIN_CONFIG_LAYOUTS.get(self.expected_config)
        if expected_layout is not None and self.action_layout != expected_layout:
            selector = "--args.run stamp-card" if expected_layout == "stamp-card" else "--args.robot-recipe block-sort"
            raise ValueError(
                f"Config {self.expected_config!r} requires action_layout={expected_layout!r}, "
                f"got {self.action_layout!r}. Select {selector}"
            )
        for name in ("runtime_hz", "reset_timeout_s", "inference_timeout_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("action_horizon", "num_episodes", "max_episode_steps", "render_size"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.action_horizon > 50:
            raise ValueError("This checkpoint predicts 50 steps; action_horizon must be <= 50")
        if not isinstance(self.rtc_enabled, bool):
            raise ValueError("rtc_enabled must be a boolean")
        if self.max_inference_delay is not None and (
            not isinstance(self.max_inference_delay, int)
            or isinstance(self.max_inference_delay, bool)
            or self.max_inference_delay < 0
        ):
            raise ValueError("max_inference_delay must be a nonnegative integer or None")
        if self.rtc_enabled:
            for name in (
                "execution_horizon",
                "action_queue_size_to_get_new_actions",
                "default_delay",
                "blend_steps",
                "delay_margin",
            ):
                value = getattr(self, name)
                if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    raise ValueError(f"{name} must be a nonnegative integer")
            if not 1 <= self.execution_horizon <= 50:
                raise ValueError("execution_horizon must be between 1 and 50")
            if not 1 <= self.action_queue_size_to_get_new_actions < self.execution_horizon:
                raise ValueError("action_queue_size_to_get_new_actions must be positive and below execution_horizon")
            if not 1 <= self.default_delay <= self.action_queue_size_to_get_new_actions:
                raise ValueError("default_delay must be positive and at most action_queue_size_to_get_new_actions")
            if self.max_inference_delay is not None and not (
                self.default_delay <= self.max_inference_delay < self.execution_horizon
            ):
                raise ValueError("max_inference_delay must be at least default_delay and below execution_horizon")
            if self.blend_steps > self.execution_horizon:
                raise ValueError("blend_steps must be <= execution_horizon")


class _ValidatedRTCPolicy:
    """Validate RPC results in absolute action space before the broker can queue them."""

    def __init__(self, environment, policy):
        self._environment = environment
        self._policy = policy
        self.failure: BaseException | None = None

    def reset(self) -> None:
        self._policy.reset()

    def infer(self, observation: dict, **rtc_kwargs) -> dict:
        try:
            return self._infer_validated(observation, **rtc_kwargs)
        except BaseException as error:
            self.failure = error
            raise

    def _infer_validated(
        self,
        observation: dict,
        *,
        prev_chunk_left_over: np.ndarray | None,
        inference_delay: int,
        execution_horizon: int,
    ) -> dict:
        frozen_prefix = None
        if prev_chunk_left_over is not None and inference_delay > 0:
            if len(prev_chunk_left_over) < inference_delay:
                raise ValueError("RTC inference_delay exceeds the available action prefix")
            frozen_prefix = prev_chunk_left_over[:inference_delay].copy()

        started = time.monotonic()
        # The websocket client adds RTC kwargs to the dict it receives.
        result = self._policy.infer(
            observation.copy(),
            prev_chunk_left_over=prev_chunk_left_over,
            inference_delay=inference_delay,
            execution_horizon=execution_horizon,
        )
        actions = self._environment.validate_chunk(result["actions"])
        if actions.shape != (50, 58):
            raise ValueError(f"Expected a full RTC action chunk with shape (50, 58), got {actions.shape}")
        # Check the server response before clipping can conceal a prefix mismatch.
        if frozen_prefix is not None and not np.allclose(
            np.asarray(result["actions"])[:inference_delay], frozen_prefix, rtol=1e-5, atol=1e-6
        ):
            raise ValueError(
                "RTC frozen action prefix does not match the sent absolute actions. "
                "Check that model.enable_training_time_rtc is true in the server configuration."
            )
        logger.info(
            "RTC chunk: inference_ms=%.1f shape=%s frozen_steps=%d",
            (time.monotonic() - started) * 1000,
            actions.shape,
            0 if frozen_prefix is None else len(frozen_prefix),
        )
        return {**result, "actions": actions}


def _log_step(step: int, observation: dict, action: np.ndarray, dry_run: bool) -> None:
    logger.info(
        "Step %d obs=%s action=%s dry_run=%s",
        step,
        np.array2string(observation["state"], separator=",", max_line_width=10000),
        np.array2string(action, separator=",", max_line_width=10000),
        dry_run,
    )


def _run_rtc_episode(environment, policy, args: Args) -> None:
    from xense_client.rtc_action_chunk_broker import RTCActionChunkBroker

    validated_policy = _ValidatedRTCPolicy(environment, policy)
    broker = RTCActionChunkBroker(
        policy=validated_policy,
        frequency_hz=args.runtime_hz,
        action_queue_size_to_get_new_actions=args.action_queue_size_to_get_new_actions,
        rtc_enabled=True,
        execution_horizon=args.execution_horizon,
        blend_steps=args.blend_steps,
        default_delay=args.default_delay,
        delay_margin=args.delay_margin,
        max_inference_delay=args.max_inference_delay,
        dry_run=args.dry_run,
        fail_fast=True,
    )
    try:
        if args.reset_on_start:
            environment.reset()
        broker.reset()
        environment.hold()
        broker.warmup(environment.get_observation(args.task))

        period = 1.0 / args.runtime_hz
        step = 0
        last_sequence = None
        if args.continuous:
            logger.info("Continuous inference enabled. Press Ctrl+C to stop.")
        while args.continuous or step < args.max_episode_steps:
            started = time.monotonic()
            observation = environment.get_observation(args.task)
            result = broker.infer(observation)
            action = result["actions"]
            if args.blend_steps:
                action = environment.validate_chunk(action[None])[0]
            environment.apply_action(action)
            step += 1
            metrics = result.get("rtc_metrics")
            if metrics and metrics["inference_seq"] != last_sequence:
                last_sequence = metrics["inference_seq"]
                logger.info("RTC dry-run: %s", metrics)
            _log_step(step, observation, action, args.dry_run)
            time.sleep(max(0.0, period - (time.monotonic() - started)))
    finally:
        try:
            environment.hold()
        finally:
            broker.stop()
    # A refill can fail after the final infer() call. The thread has joined,
    # so catch that failure before main can reuse the connection.
    broker.raise_if_failed()
    if validated_policy.failure is not None:
        raise validated_policy.failure


def run_episode(environment, policy, args: Args) -> None:
    """Execute a synchronous or RTC episode at the configured control rate."""
    if args.rtc_enabled:
        _run_rtc_episode(environment, policy, args)
        return

    if args.reset_on_start:
        environment.reset()
    policy.reset()
    step = 0
    period = 1.0 / args.runtime_hz
    if args.continuous:
        logger.info("Continuous inference enabled. Press Ctrl+C to stop.")
    while args.continuous or step < args.max_episode_steps:
        environment.hold()
        observation = environment.get_observation(args.task)
        started = time.monotonic()
        result = policy.infer(observation)
        actions = environment.validate_chunk(result["actions"])
        if len(actions) < args.action_horizon:
            raise ValueError(f"Server returned {len(actions)} steps, requested {args.action_horizon}")
        logger.info("Chunk: inference_ms=%.1f shape=%s", (time.monotonic() - started) * 1000, actions.shape)
        count = args.action_horizon
        if not args.continuous:
            count = min(count, args.max_episode_steps - step)
        for index in range(count):
            started = time.monotonic()
            if index:
                observation = environment.get_observation(args.task)
            environment.apply_action(actions[index])
            step += 1
            _log_step(step, observation, actions[index], args.dry_run)
            time.sleep(max(0.0, period - (time.monotonic() - started)))
    environment.hold()


def main(args: Args) -> None:
    """Use --args.run stamp-card for RTC or add --args.no-rtc-enabled for synchronous inference.

    --args.dry-run still connects the robot and enables position holding.
    """
    args.validate()
    log_path = Path(args.log_file).expanduser()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path)],
        force=True,
    )
    logger.info(run_config.describe(args, Args, RUNS_DIR))
    logger.info("Settings: %s", args)
    logger.info("State/action field order: %s", get_action_keys(args.action_layout))

    if args.rtc_enabled:
        from xense_client.rtc_action_chunk_broker import RTCActionChunkBroker

        broker_path = inspect.getfile(RTCActionChunkBroker)
        logger.info("RTC broker: %s", broker_path)
        missing = {"fail_fast", "max_inference_delay"} - inspect.signature(RTCActionChunkBroker).parameters.keys()
        if missing:
            raise RuntimeError(
                f"Incompatible RTC broker at {broker_path} (missing {', '.join(sorted(missing))}). "
                "Start a fresh Python process using this checkout's packages/xense-client/src."
            )

    # Lazy imports keep --help and schema tests usable without hardware SDKs.
    from lerobot.robots.tianji_arm_wuji import TianjiArmWuji
    from xense_client.websocket_client_policy import WebsocketClientPolicy

    from examples.bi_tianji_wuji.env import TianjiWujiEnvironment
    from examples.bi_tianji_wuji.recipe import load_robot_config

    config = load_robot_config(args.robot_recipe)
    if 1.0 / args.runtime_hz >= config.command_timeout_s:
        raise ValueError("runtime_hz is too low for the robot command_timeout_s")
    policy = WebsocketClientPolicy(host=args.host, port=args.port, request_timeout_s=args.inference_timeout_s)
    environment = None
    try:
        metadata = policy.get_server_metadata()
        logger.info("Server metadata: %s", metadata)
        if metadata.get("config") != args.expected_config:
            raise ValueError(
                f"Wrong policy server: expected config {args.expected_config!r}, got {metadata.get('config')!r}"
            )
        environment = TianjiWujiEnvironment(
            TianjiArmWuji(config),
            dry_run=args.dry_run,
            render_size=args.render_size,
            reset_timeout_s=args.reset_timeout_s,
            action_layout=args.action_layout,
        )
        if args.dry_run:
            logger.info(
                "Dry-run: suppress policy/reset actions and shutdown homing; driver connect still enables position holding"
            )
        environment.connect()
        for episode in range(args.num_episodes):
            logger.info("Episode %d", episode + 1)
            run_episode(environment, policy, args)
    except KeyboardInterrupt:
        logger.info("Interrupted; stopping without automatic homing")
    except Exception:
        logger.exception("Deployment failed; stopping without automatic homing")
        raise
    finally:
        if environment is not None:
            try:
                environment.hold()
            except Exception:
                logger.exception("Failed to hold arms during shutdown")
            try:
                environment.disconnect()
            except Exception:
                logger.exception("Failed to disconnect robot")
        policy.disconnect()


if __name__ == "__main__":
    # Shared robot environments can have another project's editable xense_client.
    # Prefer the matching checkout only for this CLI, before importing any client modules.
    client_src = Path(__file__).resolve().parents[2] / "packages" / "xense-client" / "src"
    if (client_src / "xense_client").is_dir():
        sys.path.insert(0, str(client_src))
    main(run_config.cli(main, Args, RUNS_DIR))
