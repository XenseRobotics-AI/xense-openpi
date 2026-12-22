"""Replay one handheld XTac-UMI episode on a bimanual Flexiv.

The synchronous loop sends one absolute target per control step at the recording
rate. It needs neither a model nor a policy server.

``rebase`` (default) composes the whole episode onto the arms' start TCPs, the way
``rebase_umi_dataset.py`` re-bases training data and the Pico teleop drives the arms,
with the episode's own first frame as the anchor::

    p_arm(t) = p_home + Rz · (p_umi(t) - p_umi(0))
    R_arm(t) = Rz · R_umi(t) · R_umi(0)ᵀ · Rzᵀ · R_home

``home`` is read from the robot (the first observation after the reset), each arm in
its own World frame. The first command advances by one playback step from home.
The rotation delta is applied
in the world frame, so the UMI/Flexiv gripper axis conventions cancel and the targets
are already in the Flexiv TCP convention.

``Rz`` is the only unknown between the gravity-aligned Pico world and the arm World
frames (both z up; the two arm frames are assumed parallel). It is estimated from the
hands alone — the headset pose and TCP velocities appended by 29D and 41D recordings
are ignored: the operator starts an episode holding the grippers roughly the way the
arms hold theirs, so the yaw is whatever turns each hand's fingertip heading onto its
arm's. Both hands give an estimate; their mean is used and their disagreement is the
measure of how well that start-pose protocol was followed.

``chunk_relative`` cuts the episode into chunks of ``action_horizon`` recorded actions.
Each chunk is encoded relative to the hand pose it starts from, so an explicit world
yaw is refused. With ``anchor_mode="measured"`` (default), each chunk is decoded from
the TCPs measured at its first step. With ``anchor_mode="planned"``, the arms follow
the preview, which chains planned endpoints from home. In both modes the measured
TCPs must be within ``max_reanchor_m`` and ``max_reanchor_deg`` of the previous target
at each chunk start.

Gripper dims pass through unchanged (normalized, 0 closed .. 1 open) in both modes.
"""

import dataclasses
import json
import math
import os
import pathlib
import time

from lerobot.utils.robot_utils import get_logger
import numpy as np
import pandas as pd

from examples.xtac_umi_bi_flexiv_rizon4_rt import gripper_frame
from examples.xtac_umi_bi_flexiv_rizon4_rt import rebase_umi_dataset as rebase
from examples.xtac_umi_bi_flexiv_rizon4_rt import replay_trajectory

logger = get_logger("UmiReplay")


def _warn(message: str) -> None:
    """Warn through whichever method this logger exposes.

    ``get_logger`` hands back an spdlog ``SinkLogger`` in the client environment (``warn``,
    no ``warning``); a stdlib logger is the other way round. The paths that warn are
    exactly the ones that must keep going.
    """
    emit = getattr(logger, "warning", None) or logger.warn
    emit(message)


HAND_DIM = rebase.HAND_DIM
_SIDES = (("left", rebase.LEFT_TCP), ("right", rebase.RIGHT_TCP))
_GRIPPER_DIMS = (9, 19)
_MODES = ("rebase", "chunk_relative")
ANCHOR_MODES = ("measured", "planned")

# Which axis of each end frame runs along the fingertips: x for XTac-UMI data,
# z for the Flexiv driver.
_UMI_FINGERTIP_AXIS = 0
_FLEXIV_FINGERTIP_AXIS = 2
# Above this elevation the fingertip's horizontal heading is too ill-conditioned to align on.
_MAX_FINGERTIP_ELEVATION_DEG = 60.0
# A gripper target crossing this opening is logged as a grasp/release event.
_GRIPPER_EVENT_THRESHOLD = 0.6
# The rate XTac-UMI data is recorded at; a dataset claiming another one is replayed at
# its own rate, which is worth saying out loud.
_RECORDING_HZ = 30.0


@dataclasses.dataclass(frozen=True)
class Episode:
    """One recorded episode, hand dims only. ``actions[t]`` is the pose reached at frame t+1."""

    states: np.ndarray  # [T, 20]
    actions: np.ndarray  # [T, 20]
    fps: float


def resolve_dataset_dir(repo_id: str, dataset_root: pathlib.Path | None = None) -> pathlib.Path:
    """``dataset_root`` if given, else ``$HF_LEROBOT_HOME/<repo_id>``."""
    if dataset_root is not None:
        return pathlib.Path(dataset_root).expanduser()
    home = os.environ.get("HF_LEROBOT_HOME", pathlib.Path.home() / ".cache/huggingface/lerobot")
    return pathlib.Path(home) / repo_id


def load_episode(dataset_dir: pathlib.Path, episode_index: int) -> Episode:
    """Read one episode's 20D hand state/action from a LeRobot v3 dataset on disk."""
    info = json.loads((dataset_dir / "meta/info.json").read_text())
    columns = ["observation.state", "action", "frame_index"]
    frames = [
        pd.read_parquet(path, columns=columns, filters=[("episode_index", "==", episode_index)])
        for path in sorted((dataset_dir / "data").rglob("*.parquet"))
    ]
    data = pd.concat(frames).sort_values("frame_index")
    if data.empty:
        raise ValueError(f"Episode {episode_index} not found in {dataset_dir} ({info['total_episodes']} episodes)")
    states = np.stack(data["observation.state"].to_numpy()).astype(np.float64)
    actions = np.stack(data["action"].to_numpy()).astype(np.float64)
    if states.shape[-1] not in rebase.SOURCE_DIMS:
        raise ValueError(f"Expected 20D, 29D or 41D per-side-grouped state, got {states.shape[-1]}D")
    if actions.shape[-1] != states.shape[-1]:
        raise ValueError(f"State/action dims differ: {states.shape[-1]}D vs {actions.shape[-1]}D")
    # The arms use only the hand pose and gripper dims, not the appended head pose or velocities.
    return Episode(states=states[:, :HAND_DIM], actions=actions[:, :HAND_DIM], fps=float(info["fps"]))


def _wrap(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


def _heading_and_elevation(axis: np.ndarray) -> tuple[float, float]:
    """Heading about world z (rad) and elevation above the horizontal (deg) of a unit vector."""
    return float(np.arctan2(axis[1], axis[0])), float(np.degrees(np.arcsin(np.clip(abs(axis[2]), 0.0, 1.0))))


@dataclasses.dataclass(frozen=True)
class YawEstimate:
    """Pico-world -> arm-World yaw (rad) from each hand's fingertip heading."""

    left: float
    right: float
    mean: float
    spread: float  # |left - right|
    max_elevation_deg: float  # steepest fingertip among both hands and both arms


def estimate_yaw(umi_start: np.ndarray, home: np.ndarray) -> YawEstimate:
    """Yaw that turns each hand's start fingertip heading onto its arm's home fingertip heading."""
    yaws, elevations = [], []
    for _, tcp in _SIDES:
        umi_axis = gripper_frame.pose9_to_matrix(umi_start[tcp])[:3, _UMI_FINGERTIP_AXIS]
        arm_axis = gripper_frame.pose9_to_matrix(home[tcp])[:3, _FLEXIV_FINGERTIP_AXIS]
        umi_heading, umi_elevation = _heading_and_elevation(umi_axis)
        arm_heading, arm_elevation = _heading_and_elevation(arm_axis)
        yaws.append(_wrap(arm_heading - umi_heading))
        elevations += [umi_elevation, arm_elevation]
    left, right = yaws
    return YawEstimate(
        left=left,
        right=right,
        mean=_wrap(left + _wrap(right - left) / 2),
        spread=abs(_wrap(left - right)),
        max_elevation_deg=max(elevations),
    )


def build_plan(episode: Episode, home: np.ndarray, yaw: float, speed_scale: float = 1.0) -> np.ndarray:
    """Arm-frame targets ``[N, 20]``, one per control step, for an episode started at ``home``.

    ``yaw`` rotates Pico-world vectors into the arm World frames. ``home`` is the 20D
    robot state at the start; only its TCP dims are used.
    """
    if not 0.0 < speed_scale <= 1.0:
        raise ValueError(f"speed_scale must be in (0, 1], got {speed_scale}")
    home = np.asarray(home, dtype=np.float64)
    start = episode.states[0]
    anchors = {side: gripper_frame.pose9_to_matrix(start[tcp]) for side, tcp in _SIDES}
    homes = {side: gripper_frame.pose9_to_matrix(home[tcp]) for side, tcp in _SIDES}
    # Source frames 0..T: the start state, then where each action lands.
    source = np.concatenate((start[None], episode.actions), axis=0)
    # rebase_poses takes the yaw to *remove* (it applies rot_z(-yaw)).
    poses = rebase.rebase_vectors(source, anchors, homes, -yaw)
    return replay_trajectory.resample(poses, speed_scale)


class UmiReplay:
    """Replays one recorded episode on the arms, one target per control step.

    The constructor checks the parameters, recording rate, poses and tracker
    relocalizations before connecting. After reset, :meth:`run` checks the full
    preview against the initial TCPs before sending any target. It rejects

    * hands that did not start the way the arms do (the two yaw estimates disagree by
      more than ``max_yaw_spread_deg``, or a fingertip is too vertical to give one) —
      skipped when ``yaw_deg`` is given, and never taken in ``chunk_relative``;
    * a target further than ``max_displacement_m`` from its arm's home,
    * in ``chunk_relative``, a step over ``max_step_m`` / ``max_step_deg``.

    At each chunk start, both anchor modes also check the measured TCPs against
    the previous target and recheck the chunk's reach and steps, including the boundary.

    A guard that trips raises: the arms stay where they are and the caller disconnects
    them. Only a run that ends normally or on a stop request resets.
    """

    def __init__(
        self,
        episode: Episode,
        *,
        replay_mode: str = "rebase",
        anchor_mode: str = "measured",
        action_horizon: int = 50,
        max_reanchor_m: float = 0.01,
        max_reanchor_deg: float = 5.0,
        yaw_deg: float | None = None,
        speed_scale: float = 1.0,
        max_step_m: float = 0.1,
        max_step_deg: float = 30.0,
        max_yaw_spread_deg: float = 15.0,
        max_displacement_m: float = 0.6,
    ) -> None:
        self._episode = episode
        self._replay_mode = replay_mode
        self._anchor_mode = anchor_mode
        self._action_horizon = action_horizon
        self._max_reanchor_m = max_reanchor_m
        self._max_reanchor_deg = max_reanchor_deg
        self._yaw_deg = yaw_deg
        self._speed_scale = speed_scale
        self._max_step_m = max_step_m
        self._max_step_deg = max_step_deg
        self._max_yaw_spread_deg = max_yaw_spread_deg
        self._max_displacement_m = max_displacement_m
        self._validate_parameters()
        self._validate_episode()
        # Chunk boundaries come from the recording, so every chunk is encoded once here,
        # before the robot is connected, and reused by both the preview and the run.
        self._chunk_indices: list[int] = []
        self._relative_chunks: list[np.ndarray] = []
        if self._replay_mode == "chunk_relative":
            self._chunk_indices = list(range(0, len(episode.actions), action_horizon))
            self._relative_chunks = self._encode_chunks()
        self._step_time = 1.0 / episode.fps
        self._stop_requested = False
        self._reset_run_state()

    # ------------------------------------------------------------------ checks

    def _validate_parameters(self) -> None:
        if self._replay_mode not in _MODES:
            raise ValueError(f"replay_mode must be one of {', '.join(_MODES)}, got {self._replay_mode!r}")
        if self._anchor_mode not in ANCHOR_MODES:
            raise ValueError(f"anchor_mode must be one of {', '.join(ANCHOR_MODES)}, got {self._anchor_mode!r}")
        if self._anchor_mode == "planned" and self._replay_mode != "chunk_relative":
            raise ValueError("planned anchoring requires replay_mode='chunk_relative'")
        horizon = self._action_horizon
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError(f"action_horizon must be a positive integer, got {horizon!r}")
        for name, value in (
            ("max_step_m", self._max_step_m),
            ("max_step_deg", self._max_step_deg),
            ("max_displacement_m", self._max_displacement_m),
            ("max_reanchor_m", self._max_reanchor_m),
            ("max_reanchor_deg", self._max_reanchor_deg),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be a positive finite number, got {value!r}")
        if not math.isfinite(self._max_yaw_spread_deg) or self._max_yaw_spread_deg < 0.0:
            raise ValueError(f"max_yaw_spread_deg must be a finite number >= 0, got {self._max_yaw_spread_deg!r}")
        if not math.isfinite(self._speed_scale) or not 0.0 < self._speed_scale <= 1.0:
            raise ValueError(f"speed_scale must be in (0, 1], got {self._speed_scale}")
        if self._yaw_deg is not None and not math.isfinite(self._yaw_deg):
            raise ValueError(f"yaw_deg must be finite, got {self._yaw_deg!r}")
        if self._replay_mode == "chunk_relative" and self._yaw_deg is not None:
            raise ValueError(
                "chunk_relative applies each chunk in the arms' own frame, so there is no yaw to give; "
                "drop yaw_deg or use replay_mode='rebase'"
            )

    def _validate_episode(self) -> None:
        episode = self._episode
        if not math.isfinite(episode.fps) or episode.fps <= 0.0:
            raise ValueError(f"Episode fps must be a positive finite number, got {episode.fps!r}")
        if episode.fps != _RECORDING_HZ:
            _warn(f"Episode is {episode.fps:g} Hz, not the usual {_RECORDING_HZ:g} Hz; replaying at its own rate")
        for name, track in (("states", episode.states), ("actions", episode.actions)):
            track = np.asarray(track)
            if track.ndim != 2 or track.shape[-1] != HAND_DIM:
                raise ValueError(f"Expected {name} of shape [T, {HAND_DIM}], got {track.shape}")
            if not len(track):
                raise ValueError(f"Episode {name} is empty")
            if not np.all(np.isfinite(track)):
                raise ValueError(f"Episode {name} contains NaN or Inf")
            for side, tcp in _SIDES:
                try:
                    gripper_frame.pose9_to_matrix(track[:, tcp])
                except ValueError as error:
                    raise ValueError(f"Episode {name} has an invalid {side} TCP pose: {error}") from error
        if len(episode.states) != len(episode.actions):
            raise ValueError(f"State/action lengths differ: {len(episode.states)} vs {len(episode.actions)}")
        source = np.concatenate((episode.states[:1], episode.actions), axis=0)
        for side, tcp in _SIDES:
            step_m, step_deg = rebase.max_frame_steps(source[:, tcp])
            if step_m > self._max_step_m or step_deg > self._max_step_deg:
                raise ValueError(
                    f"{side} tracker jumps {step_m:.3f} m / {step_deg:.1f} deg in one frame "
                    f"(limits {self._max_step_m} m / {self._max_step_deg} deg): relocalization, not replayable"
                )

    def _reset_run_state(self) -> None:
        self._plan: np.ndarray | None = None
        self._planned_chunks: list[np.ndarray] = []
        self._home: np.ndarray | None = None
        self._yaw = 0.0
        self._stop_reason: str | None = None
        self._sent: list[np.ndarray] = []
        self._states: list[np.ndarray] = []
        self._times: list[float] = []
        self._tracking_errors: list[np.ndarray] = []
        self._last_sent: np.ndarray | None = None
        self._segment_starts: list[int] = []
        self._segment_anchors: list[np.ndarray] = []
        self._segment_previous: list[np.ndarray] = []

    # --------------------------------------------------------------- public API

    @property
    def plan(self) -> np.ndarray | None:
        """The targets built from the arms' start TCPs, before anything was sent."""
        return self._plan

    @property
    def stop_reason(self) -> str | None:
        """Why the run ended early, if it did."""
        return self._stop_reason

    def request_stop(self) -> None:
        """Ask the loop to stop before its next target. Safe to call from a signal handler."""
        self._stop_requested = True

    def run(self, environment, *, dry_run: bool) -> None:
        """Reset the arms, check the whole plan against them, then send it step by step.

        The environment must offer ``reset()``, ``get_observation()`` (with a 20D ``state``),
        ``apply_action({"actions": ...})`` and ``rt_moving``. Disconnecting is the caller's job.
        With ``dry_run`` nothing is sent: the plan is still built from the arms' real start
        TCPs, and in ``chunk_relative`` the later chunks are anchored on the planned end of
        the chunk before them. With ``anchor_mode='planned'`` these same targets are
        dispatched on a live run. Normal completion and stop requests reset the arms.
        A guard failure raises and leaves disconnecting to the caller.
        """
        self._reset_run_state()
        # The CLI installs stop handlers before connecting the robot.
        if self._stop_requested:
            self._stop_reason = "stop requested"
            return
        environment.reset()
        home = self._read_state(environment)
        self._home = home
        self._plan = self._build_preview(home)
        if dry_run:
            logger.info("DRY RUN: the plan is built and reported, no target is sent")
            environment.reset()
            return
        self._deadline = time.perf_counter() + self._step_time
        try:
            if self._replay_mode == "rebase":
                self._run_open_loop(environment, self._plan)
            else:
                self._run_chunked(environment, home)
        except Exception as error:
            # The CLI saves partial trajectories on failure before propagating the error.
            self._stop_reason = str(error)
            raise
        environment.reset()

    def save_trajectory(self, path: pathlib.Path) -> None:
        """Write the planned and the measured trajectory to an ``.npz`` for offline analysis.

        ``plan`` is what the pre-check built from the arms' start TCPs and ``sent`` what went
        out. Only measured anchoring adjusts the targets during execution.
        ``anchor_mode`` is empty for ``rebase``. ``segment_anchors`` always records the
        measured states at chunk starts. ``states[k]`` is the robot state read just
        before ``sent[k]`` was sent, so ``states[k + 1]`` is the response to ``sent[k]``.
        """
        if self._plan is None or self._home is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            plan=self._plan,
            sent=np.stack(self._sent) if self._sent else np.zeros((0, HAND_DIM)),
            states=np.stack(self._states) if self._states else np.zeros((0, HAND_DIM)),
            times=np.asarray(self._times),
            home=self._home,
            yaw_deg=np.degrees(self._yaw),
            speed_scale=self._speed_scale,
            fps=self._episode.fps,
            umi_start=self._episode.states[0],
            replay_mode=self._replay_mode,
            anchor_mode=self._anchor_mode if self._replay_mode == "chunk_relative" else "",
            action_horizon=self._action_horizon,
            segment_starts=np.asarray(self._segment_starts, dtype=np.int64),
            segment_anchors=(np.stack(self._segment_anchors) if self._segment_anchors else np.zeros((0, HAND_DIM))),
            segment_previous=(np.stack(self._segment_previous) if self._segment_previous else np.zeros((0, HAND_DIM))),
            stop_reason=self._stop_reason or "",
        )
        logger.info(f"Trajectory saved to {path} ({len(self._sent)} of {len(self._plan)} steps executed)")

    def tracking_summary(self) -> str:
        """Distance between each sent target and the TCP one step later (includes the servo lag)."""
        if not self._tracking_errors:
            summary = "Tracking: no steps executed"
        else:
            errors = np.stack(self._tracking_errors) * 1000
            summary = "Tracking error, target vs TCP one step later: " + ", ".join(
                f"{side} mean {errors[:, i].mean():.1f} mm / max {errors[:, i].max():.1f} mm"
                for i, (side, _) in enumerate(_SIDES)
            )
        return f"{summary}; stopped: {self._stop_reason}" if self._stop_reason else summary

    # ------------------------------------------------------------------ preview

    def _read_state(self, environment) -> np.ndarray:
        state = np.array(environment.get_observation()["state"], dtype=np.float64, copy=True)
        if state.shape != (HAND_DIM,):
            raise ValueError(f"Expected a 20D robot state, got {state.shape}")
        if not np.all(np.isfinite(state)):
            raise ValueError("Refusing to replay from a state containing NaN or Inf")
        for side, tcp in _SIDES:
            try:
                gripper_frame.pose9_to_matrix(state[tcp])
            except ValueError as error:
                raise ValueError(f"Invalid {side} TCP pose in the robot state: {error}") from error
        return state

    def _encode_chunks(self) -> list[np.ndarray]:
        """Encode every chunk once, measuring the first recorded step of each on the raw frames.

        A chunk starts on ``states[s]`` and its first target is ``actions[s]``. A reduced
        speed interpolates that step down, so it is measured here, before the robot is
        connected, where a bad recording cannot hide behind the slow-down.
        """
        episode = self._episode
        chunks = []
        for source_index in self._chunk_indices:
            first = np.stack((episode.states[source_index], episode.actions[source_index]))
            for side, tcp in _SIDES:
                step_m, step_deg = rebase.max_frame_steps(first[:, tcp])
                if step_m > self._max_step_m or step_deg > self._max_step_deg:
                    raise ValueError(
                        f"{side} hand jumps {step_m:.3f} m / {step_deg:.1f} deg from the state to the first "
                        f"action of the chunk at {source_index} (limits {self._max_step_m} m / "
                        f"{self._max_step_deg} deg): relocalization, not replayable"
                    )
            chunks.append(
                replay_trajectory.encode_chunk(
                    episode.states[source_index],
                    episode.actions[source_index : source_index + self._action_horizon],
                )
            )
        return chunks

    def _start_pose(self, anchor: np.ndarray, source_index: int) -> np.ndarray:
        """The anchor TCPs with the recorded gripper openings of the chunk's first frame."""
        start = np.array(anchor, dtype=np.float64)
        for dim in _GRIPPER_DIMS:
            start[dim] = self._episode.states[source_index][dim]
        return start

    def _chunk_targets(self, anchor: np.ndarray, chunk: int) -> np.ndarray:
        """One chunk's targets, decoded onto ``anchor`` and spread over the control steps."""
        start = self._start_pose(anchor, self._chunk_indices[chunk])
        poses = np.concatenate((start[None], replay_trajectory.decode_chunk(start, self._relative_chunks[chunk])))
        return replay_trajectory.resample(poses, self._speed_scale)

    def _build_preview(self, home: np.ndarray) -> np.ndarray:
        self._log_home(home)
        if self._replay_mode == "rebase":
            plan = self._preview_rebase(home)
        else:
            plan = self._preview_chunks(home)
        episode = self._episode
        logger.info(
            f"Plan: {len(plan)} steps, {len(plan) / episode.fps:.1f} s at {episode.fps:g} Hz "
            f"(source {len(episode.actions) / episode.fps:.1f} s, speed x{self._speed_scale:g}, "
            f"mode {self._replay_mode})"
        )
        return plan

    def _preview_rebase(self, home: np.ndarray) -> np.ndarray:
        episode = self._episode
        estimate = estimate_yaw(episode.states[0], home)
        logger.info(
            f"Yaw from fingertip headings: left {np.degrees(estimate.left):+.1f} deg, "
            f"right {np.degrees(estimate.right):+.1f} deg (spread {np.degrees(estimate.spread):.1f} deg, "
            f"steepest fingertip {estimate.max_elevation_deg:.0f} deg)"
        )
        if self._yaw_deg is not None:
            yaw = np.radians(self._yaw_deg)
            logger.info(f"Using the given yaw {self._yaw_deg:+.1f} deg")
        else:
            if estimate.max_elevation_deg > _MAX_FINGERTIP_ELEVATION_DEG:
                raise ValueError(
                    f"A fingertip is {estimate.max_elevation_deg:.0f} deg from horizontal, too steep to "
                    "take a heading from; pass the yaw explicitly"
                )
            if np.degrees(estimate.spread) > self._max_yaw_spread_deg:
                raise ValueError(
                    f"The two hands disagree on the yaw by {np.degrees(estimate.spread):.1f} deg "
                    f"(limit {self._max_yaw_spread_deg} deg): the episode did not start in the arms' "
                    "start pose. Pass the yaw explicitly to replay it anyway"
                )
            yaw = estimate.mean
            logger.info(f"Using the mean yaw {np.degrees(yaw):+.1f} deg")
        self._yaw = float(yaw)
        plan = build_plan(episode, home, yaw, self._speed_scale)
        self._check_targets(plan, home, home, enforce_steps=False, context="plan")
        return plan

    def _preview_chunks(self, home: np.ndarray) -> np.ndarray:
        """Every chunk anchored on the planned end of the one before it, from ``home`` on."""
        anchor = home
        chunks = []
        for chunk, source_index in enumerate(self._chunk_indices):
            targets = self._chunk_targets(anchor, chunk)
            self._check_targets(targets, home, anchor, enforce_steps=True, context=f"chunk at action {source_index}")
            chunks.append(targets)
            anchor = targets[-1].copy()
        logger.info(
            f"chunk_relative: {len(chunks)} chunk(s) of up to {self._action_horizon} recorded actions, "
            f"previewed on the planned end of the previous chunk (anchor_mode {self._anchor_mode})"
        )
        plan = np.concatenate(chunks, axis=0)
        if self._anchor_mode == "planned":
            # Keep views into the plan at the actual resampled boundaries, including a short tail.
            ends = np.cumsum([len(chunk) for chunk in chunks])
            self._planned_chunks = np.split(plan, ends[:-1])
        return plan

    def _log_home(self, home: np.ndarray) -> None:
        start = self._episode.states[0]
        logger.info(
            "Home TCP (m): "
            + ", ".join(f"{side} {home[tcp][:3].round(4).tolist()}" for side, tcp in _SIDES)
            + f"; TCP-to-TCP distance at the UMI start "
            f"{np.linalg.norm(start[rebase.LEFT_TCP][:3] - start[rebase.RIGHT_TCP][:3]):.3f} m"
        )

    def _check_targets(
        self, targets: np.ndarray, home: np.ndarray, previous: np.ndarray, *, enforce_steps: bool, context: str
    ) -> None:
        """Reach from the first home, and the largest step once the boundary is included."""
        for side, tcp in _SIDES:
            offsets = targets[:, tcp][:, :3] - home[tcp][:3]
            reach = float(np.linalg.norm(offsets, axis=-1).max())
            step_m, step_deg = rebase.max_frame_steps(np.concatenate((previous[None, tcp], targets[:, tcp])))
            logger.info(
                f"{side}: offset from home min {offsets.min(0).round(3).tolist()} "
                f"max {offsets.max(0).round(3).tolist()} m, reach {reach:.3f} m, "
                f"peak {step_m * self._episode.fps:.2f} m/s / {step_deg * self._episode.fps:.0f} deg/s"
            )
            if reach > self._max_displacement_m:
                raise ValueError(
                    f"{side} {context} reaches {reach:.6f} m from home (limit {self._max_displacement_m} m)"
                )
            if enforce_steps and (step_m > self._max_step_m or step_deg > self._max_step_deg):
                raise ValueError(
                    f"{side} {context} steps {step_m:.3f} m / {step_deg:.1f} deg in one control step "
                    f"(limits {self._max_step_m} m / {self._max_step_deg} deg)"
                )

    def _check_reanchor(self, state: np.ndarray, previous: np.ndarray, source_index: int) -> None:
        """Compare the live TCPs with the reset pose or the last dispatched target."""
        reference = "previous target" if source_index else "reset pose"
        for side, tcp in _SIDES:
            step_m, step_deg = rebase.max_frame_steps(np.stack((previous[tcp], state[tcp])))
            error = (
                f"{side} TCP at action {source_index} is {step_m * 1000:.1f} mm / {step_deg:.1f} deg from {reference}"
            )
            if step_m > self._max_reanchor_m or step_deg > self._max_reanchor_deg:
                consequence = (
                    "stopping instead of re-anchoring" if self._anchor_mode == "measured" else "stopping replay"
                )
                raise ValueError(
                    f"{error} (limits {self._max_reanchor_m * 1000:g} mm / {self._max_reanchor_deg:g} deg), "
                    f"{consequence}"
                )
            logger.info(error)

    # --------------------------------------------------------------------- loop

    def _run_open_loop(self, environment, plan: np.ndarray) -> None:
        for target in plan:
            state = self._read_state(environment)
            if not self._send(environment, state, target):
                return
            self._pace()

    def _run_chunked(self, environment, home: np.ndarray) -> None:
        previous = home
        for chunk, source_index in enumerate(self._chunk_indices):
            if self._stop_requested:
                self._stop_reason = self._stop_reason or "stop requested"
                return
            # Both modes check the live TCPs before the first command of every chunk.
            state = self._read_state(environment)
            self._check_reanchor(state, previous, source_index)
            if self._anchor_mode == "planned":
                targets = self._planned_chunks[chunk]
            else:
                targets = self._chunk_targets(state, chunk)
            self._check_targets(targets, home, previous, enforce_steps=True, context=f"chunk at action {source_index}")
            self._segment_starts.append(source_index)
            self._segment_anchors.append(state.copy())
            self._segment_previous.append(previous.copy())
            for position, target in enumerate(targets):
                if position:
                    state = self._read_state(environment)
                if not self._send(environment, state, target):
                    return
                previous = self._sent[-1]
                self._pace()

    def _send(self, environment, state: np.ndarray, target: np.ndarray) -> bool:
        """Record and send one target. False when a stop was requested before it."""
        if self._stop_requested:
            self._stop_reason = self._stop_reason or "stop requested"
            logger.info("Stop requested; no further target is sent")
            return False
        if environment.rt_moving:
            raise RuntimeError("The arms are executing an RT trajectory (rt_moving) and cannot accept TCP targets")
        if self._last_sent is not None:
            self._tracking_errors.append(
                np.array([np.linalg.norm(state[tcp][:3] - self._last_sent[tcp][:3]) for _, tcp in _SIDES])
            )
        self._log_gripper_events(len(self._sent), state, target)
        command = target.astype(np.float32)
        environment.apply_action({"actions": command})
        self._sent.append(command)
        self._states.append(state)
        self._times.append(time.time())
        self._last_sent = self._sent[-1]
        return True

    def _pace(self) -> None:
        """Hold the recording rate. An overrun is dropped, never caught up."""
        remaining = self._deadline - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)
        elif len(self._sent) % 20 == 0:
            _warn(f"Replay step {len(self._sent)} overran its {self._step_time * 1000:.1f} ms period")
        self._deadline = time.perf_counter() + self._step_time

    def _log_gripper_events(self, index: int, state: np.ndarray, target: np.ndarray) -> None:
        """Log where each arm is, relative to its home, when its gripper target closes or opens.

        These are the moments the TCP should be at an object, so they are the points to
        compare against the scene when the replay lands off target.
        """
        if index == 0 or self._home is None or self._last_sent is None:
            return
        for (side, tcp), dim in zip(_SIDES, _GRIPPER_DIMS, strict=True):
            before = self._last_sent[dim] < _GRIPPER_EVENT_THRESHOLD
            after = target[dim] < _GRIPPER_EVENT_THRESHOLD
            if before == after:
                continue
            planned = target[tcp][:3] - self._home[tcp][:3]
            measured = state[tcp][:3] - self._home[tcp][:3]
            logger.info(
                f"{side} gripper {'CLOSE' if after else 'OPEN'} at step {index}: offset from home "
                f"planned {planned.round(3).tolist()} m, measured {measured.round(3).tolist()} m"
            )
