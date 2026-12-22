#!/usr/bin/env python
"""Replay one handheld XTac-UMI episode on a BiFlexiv Rizon4 RT without a policy server.

The default rebase mode plans the whole trajectory from the reset pose.
On forward-04, chunk_relative supports measured and planned TCP anchors.
See runs/replay-chunk-relative.yaml for a preset.

Dry runs connect and reset the arms. They preview the full motion using planned
chunk endpoints, so they cannot predict actual tracking error or drift.
"""

from dataclasses import dataclass
import pathlib
import signal
import time
from typing import Literal

from lerobot.utils.robot_utils import get_logger

import examples.bi_flexiv_rizon4_rt.recipe as _recipe
import examples.run_config as _run_config
from examples.xtac_umi_bi_flexiv_rizon4_rt import umi_replay as _umi_replay
from examples.xtac_umi_bi_flexiv_rizon4_rt.env import XtacUmiBiFlexivRizon4RTEnvironment

logger = get_logger("XtacUmiReplay")

RUNS_DIR = pathlib.Path(__file__).parent / "runs"

# The replay modes umi_replay implements; rebase is what this CLI has always done.
REPLAY_MODES = ("rebase", "chunk_relative")

# The only ordered arm pair the chunk-relative TCP axis mapping was checked on: left
# Rizon4-063774, right Rizon4R-062090 (mirrored-v1 recordings, coincident TCP origins).
FORWARD04_ARM_PAIR = ("Rizon4-063774", "Rizon4R-062090")

# rebase_umi_dataset.py writes this into a re-based dataset. Its poses are already in
# the arm frame, so there is no recording-frame motion left to replay chunk by chunk.
REBASE_PROVENANCE = pathlib.Path("meta/rebase.json")


def _warn(message: str) -> None:
    """Warn through whichever method this logger exposes.

    ``get_logger`` hands back an spdlog ``SinkLogger`` in the client environment (``warn``,
    no ``warning``); a stdlib logger is the other way round. The path that warns here is
    the cleanup path, which must keep going.
    """
    emit = getattr(logger, "warning", None) or logger.warn
    emit(message)


@dataclass
class Args:
    """Arguments for replaying an XTac-UMI episode on BiFlexiv Rizon4 RT.

    Any of these can be preset in a run YAML under runs/ and selected with
    --args.run; flags still win over the file. See examples/run_config.py.
    """

    # Which run YAML to take the settings below from (a name under runs/, or a path).
    run: str | None = None

    # Bench recipe: a name under examples/bi_flexiv_rizon4_rt/recipes/ or a path to any
    # recipe YAML (e.g. lerobot-xense recipes/teleop/bi_flexiv_rizon4_rt/forward-04-taccap.yaml).
    robot_recipe: str | None = None

    # Episode to replay: a LeRobot v3 dataset with 20D, 29D or 41D per-side-grouped state/action.
    repo_id: str | None = None
    # Dataset directory; defaults to $HF_LEROBOT_HOME/<repo_id>.
    dataset_root: pathlib.Path | None = None
    # Episode index within the dataset.
    episode: int = 0

    # rebase: compose the motion onto the arms' start TCPs (any bench).
    # chunk_relative: apply recorded motion in chunks on forward-04 (raw dataset only).
    replay_mode: Literal["rebase", "chunk_relative"] = "rebase"
    # Recorded actions per chunk, before speed scaling.
    action_horizon: int = 50
    # For chunk_relative, start each chunk at the measured TCPs (measured)
    # or follow the preview continuously from the reset pose (planned).
    anchor_mode: Literal["measured", "planned"] = "measured"
    # Stop if a measured TCP differs from the last target by more than these
    # limits at a chunk boundary. Applies to both anchor modes.
    max_reanchor_m: float = 0.01
    max_reanchor_deg: float = 5.0

    # Pico-world -> arm-World yaw in degrees. None = estimate it from the two hands'
    # start fingertip headings; giving it also skips the start-pose consistency checks.
    # chunk_relative uses TCP-relative motion and refuses an explicit yaw.
    yaw_deg: float | None = None
    # Playback speed relative to the recording, in (0, 1].
    speed_scale: float = 1.0
    # A single source frame stepping more than this marks a tracker relocalization.
    max_step_m: float = 0.1
    # Same, for the single-frame rotation step.
    max_step_deg: float = 30.0
    # Largest allowed disagreement between the two hands' yaw estimates.
    max_yaw_spread_deg: float = 15.0
    # Largest allowed distance of any target from its arm's start TCP.
    max_displacement_m: float = 0.6

    # Robot run tuning (applied on top of the recipe)
    go_to_start: bool = True
    stiffness_ratio: float = 0.2
    inner_control_hz: int = 1000
    interpolate_cmds: bool = True
    log_level: str = "INFO"

    # Where each run's planned and measured trajectory is written (.npz); None disables it.
    trajectory_dir: pathlib.Path | None = pathlib.Path("replay_logs")

    # Build and report the plan without sending any target; the arms still connect and
    # reset. Pass --args.no-dry-run to move.
    dry_run: bool = True


def check_args(args: Args) -> None:
    """Refuse flags that cannot run, before anything is loaded or connected."""
    if args.replay_mode not in REPLAY_MODES:
        raise SystemExit(f"--args.replay-mode must be one of {', '.join(REPLAY_MODES)}, got {args.replay_mode!r}")
    if args.anchor_mode not in _umi_replay.ANCHOR_MODES:
        raise SystemExit(
            f"--args.anchor-mode must be one of {', '.join(_umi_replay.ANCHOR_MODES)}, got {args.anchor_mode!r}"
        )
    if args.replay_mode == "rebase" and args.anchor_mode == "planned":
        raise SystemExit("--args.anchor-mode planned needs --args.replay-mode chunk_relative")
    if args.action_horizon < 1:
        raise SystemExit(f"--args.action-horizon must be >= 1, got {args.action_horizon}")


def _check_dataset(args: Args, dataset_dir: pathlib.Path) -> None:
    """chunk_relative replays a recording in its own frame, so refuse a re-based dataset."""
    if args.replay_mode == "chunk_relative" and (dataset_dir / REBASE_PROVENANCE).exists():
        raise SystemExit(
            f"{dataset_dir} is a re-based dataset ({REBASE_PROVENANCE} is there): its poses are already in the "
            "arm frame. Point chunk_relative at the original mirrored-v1 recording."
        )


def _check_arm_pair(args: Args, robot_config) -> None:
    """chunk_relative needs the TCP axis mapping checked on forward-04, and only there."""
    if args.replay_mode != "chunk_relative":
        return
    arm_pair = (robot_config.left_robot_sn, robot_config.right_robot_sn)
    if arm_pair != FORWARD04_ARM_PAIR:
        raise SystemExit(
            f"chunk_relative replay needs the forward-04 arm pair {FORWARD04_ARM_PAIR} in that order "
            f"(mirrored-v1 TCP axes); this recipe has {arm_pair}. Use --args.replay-mode rebase on this bench."
        )
    logger.info(
        "chunk_relative replay: forward-04 TCP axes for both hands "
        "(UMI +X/+Y/+Z = Flexiv +Z/+X/+Y; mirrored-v1 recordings, coincident TCP origins assumed)"
    )


def _install_stop_handlers(replay: _umi_replay.UmiReplay) -> dict[int, object]:
    """Ask the replay to stop on SIGINT/SIGTERM; return the handlers to put back."""

    def handler(signum: int, frame: object) -> None:
        del frame
        replay.request_stop()

    return {signum: signal.signal(signum, handler) for signum in (signal.SIGINT, signal.SIGTERM)}


def _restore_signal_handlers(previous: dict[int, object]) -> None:
    """Put the process's own handlers back, whatever the replay did."""
    for signum, handler in previous.items():
        signal.signal(signum, handler)


def main(args: Args) -> None:
    """Replay one recorded episode: load, precheck, connect, run, disconnect."""
    logger.info(_run_config.describe(args, Args, RUNS_DIR))
    check_args(args)
    if args.robot_recipe is None:
        raise SystemExit(
            f"No bench selected. Pass --args.robot-recipe <name>. Recipes: {', '.join(_recipe.available_recipes())}."
        )
    if args.repo_id is None and args.dataset_root is None:
        raise SystemExit("No episode selected. Pass --args.repo-id (or --args.dataset-root) and --args.episode.")

    # Load the episode and build the replay before touching the arms: umi_replay prechecks
    # the recording while constructing, so a bad dataset or flag costs no connection.
    dataset_dir = _umi_replay.resolve_dataset_dir(args.repo_id or "", args.dataset_root)
    _check_dataset(args, dataset_dir)
    episode = _umi_replay.load_episode(dataset_dir, args.episode)
    replay = _umi_replay.UmiReplay(
        episode,
        replay_mode=args.replay_mode,
        action_horizon=args.action_horizon,
        anchor_mode=args.anchor_mode,
        max_reanchor_m=args.max_reanchor_m,
        max_reanchor_deg=args.max_reanchor_deg,
        yaw_deg=args.yaw_deg,
        speed_scale=args.speed_scale,
        max_step_m=args.max_step_m,
        max_step_deg=args.max_step_deg,
        max_yaw_spread_deg=args.max_yaw_spread_deg,
        max_displacement_m=args.max_displacement_m,
    )
    logger.info(
        f"Episode {args.episode} of {dataset_dir}: {len(episode.actions)} frames, "
        f"{len(episode.actions) / episode.fps:.1f} s at {episode.fps:g} Hz"
    )
    summary = f"Replay mode: {args.replay_mode}, speed x{args.speed_scale:g}"
    if args.replay_mode == "chunk_relative":
        summary += (
            f", {args.action_horizon}-step chunks, anchor mode {args.anchor_mode} "
            f"(chunk start limits {args.max_reanchor_m * 1000:g} mm / {args.max_reanchor_deg:g} deg)"
        )
    logger.info(summary)

    # Decoding the recipe does not connect, so the arm-pair refusal below is still
    # raised before the environment is built.
    recipe_path = _recipe.resolve_recipe_path(args.robot_recipe)
    robot_config = _recipe.load_robot_config(
        recipe_path,
        use_force=False,
        go_to_start=args.go_to_start,
        stiffness_ratio=args.stiffness_ratio,
        inner_control_hz=args.inner_control_hz,
        interpolate_cmds=args.interpolate_cmds,
        enable_tactile=False,
        log_level=args.log_level,
    )
    logger.info(
        f"Robot recipe: {recipe_path} "
        f"(left={robot_config.left_robot_sn}, right={robot_config.right_robot_sn}, "
        f"gripper={robot_config.gripper.type if robot_config.gripper else None})"
    )
    _check_arm_pair(args, robot_config)

    environment = None
    previous_handlers = _install_stop_handlers(replay)
    try:
        if args.dry_run:
            logger.info("DRY RUN: the robot connects and resets, the plan is previewed, no target is sent")
        environment = XtacUmiBiFlexivRizon4RTEnvironment(robot_config, setup_robot=True)
        replay.run(environment, dry_run=args.dry_run)
        if not args.dry_run:
            logger.info(replay.tracking_summary())
    finally:
        try:
            try:
                if environment is not None:
                    environment.disconnect()
            except Exception as error:
                _warn(f"Error while disconnecting: {error}")
            if args.trajectory_dir is not None:
                stamp = time.strftime("%Y%m%d_%H%M%S")
                replay.save_trajectory(args.trajectory_dir / f"episode{args.episode}_{stamp}.npz")
        finally:
            _restore_signal_handlers(previous_handlers)


if __name__ == "__main__":
    main(_run_config.cli(main, Args, RUNS_DIR))
