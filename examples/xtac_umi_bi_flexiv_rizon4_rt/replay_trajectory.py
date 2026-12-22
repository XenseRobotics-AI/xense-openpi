"""Convert mirrored-v1 hand motions to absolute forward-04 Flexiv targets.

Each chunk shares one recorded reference pose per hand. The measured TCPs
anchor the whole chunk during playback. Both tools must share a TCP origin.
The gripper openings at indices 9 and 19 of the 20D vectors stay absolute.
"""

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial.transform import Slerp

from examples.xtac_umi_bi_flexiv_rizon4_rt import gripper_frame
from examples.xtac_umi_bi_flexiv_rizon4_rt import rebase_umi_dataset as rebase

HAND_DIM = rebase.HAND_DIM
_SIDES = (("left", rebase.LEFT_TCP), ("right", rebase.RIGHT_TCP))

# C embedded in SE(3): a pure rotation, so this assumes coincident TCP origins.
_BASIS = np.eye(4)
_BASIS[:3, :3] = gripper_frame.UMI_AXES_IN_FLEXIV


def _as_vector(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (HAND_DIM,):
        raise ValueError(f"Expected {name} shaped [{HAND_DIM}], got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values")
    return array


def _as_chunk(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != HAND_DIM:
        raise ValueError(f"Expected {name} shaped [L, {HAND_DIM}], got {array.shape}")
    if len(array) == 0:
        raise ValueError(f"Expected at least one target in {name}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values")
    return array


def encode_chunk(state: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Relative motion of one segment, "inv(T_state) @ T_action" per hand.

    state is the segment anchor frame of the recording and actions the [L, 20]
    absolute next-frame poses that follow it (action[t] is the pose at t + 1), both in
    the recording mirrored-v1 axes. The two hands are encoded independently, each
    against its own anchor. Gripper openings (dims 9 and 19) pass through unchanged.
    """
    reference = _as_vector(state, "state")
    targets = _as_chunk(actions, "actions")
    relative = targets.copy()  # gripper dims pass through
    for _, tcp in _SIDES:
        anchor = np.linalg.inv(gripper_frame.pose9_to_matrix(reference[tcp]))
        relative[:, tcp] = gripper_frame.matrix_to_pose9(anchor @ gripper_frame.pose9_to_matrix(targets[:, tcp]))
    return relative


def decode_chunk(robot_state: np.ndarray, relative_actions: np.ndarray) -> np.ndarray:
    """Absolute Flexiv targets for one segment, "H @ C @ dT @ inv(C)" per hand.

    robot_state is the measured 20D robot state in Flexiv TCP axes, read at the start
    of the segment, and relative_actions the [L, 20] motion encode_chunk produced. Each
    hand is decoded against its own measured TCP, so one hand measurement never moves
    the other. No interpolation happens here: the result has one target per source
    frame, ready for resample. Gripper openings (dims 9 and 19) pass through unchanged.
    """
    measured = _as_vector(robot_state, "robot_state")
    relative = _as_chunk(relative_actions, "relative_actions")
    targets = relative.copy()  # gripper dims pass through
    for _, tcp in _SIDES:
        home = gripper_frame.pose9_to_matrix(measured[tcp])
        delta = gripper_frame.pose9_to_matrix(relative[:, tcp])
        targets[:, tcp] = gripper_frame.matrix_to_pose9(home @ _BASIS @ delta @ _BASIS.T)
    return targets


def resample(poses: np.ndarray, speed_scale: float) -> np.ndarray:
    """Targets for each control step from [T+1, 20] poses at source frames 0..T.

    Step k aims at source time (k+1) * speed_scale: positions and grippers interpolate
    linearly, orientations by slerp. The last source frame is always the last target.

    The first pose is where the segment starts (the measured TCP for a decoded
    segment), so call this per segment: interpolating across a re-anchored boundary
    would smooth away the correction the next segment makes.
    """
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != HAND_DIM or len(poses) < 2:
        raise ValueError(f"Expected poses shaped [T+1, {HAND_DIM}] with T >= 1, got {poses.shape}")
    if not np.all(np.isfinite(poses)):
        raise ValueError("poses must contain finite values")
    if not 0.0 < speed_scale <= 1.0:
        raise ValueError(f"speed_scale must be in (0, 1], got {speed_scale}")

    last = len(poses) - 1
    if speed_scale == 1.0:
        return poses[1:].copy()
    source_times = np.arange(len(poses), dtype=np.float64)
    times = np.arange(1, int(np.floor(last / speed_scale)) + 1) * speed_scale
    # A complete step can fall just short of the endpoint (e.g. 50 * 0.58).
    if np.isclose(times[-1], last, rtol=1e-14, atol=0.0):
        times[-1] = last
    else:
        times = np.append(times, last)

    out = np.stack([np.interp(times, source_times, poses[:, dim]) for dim in range(HAND_DIM)], axis=-1)
    for _, tcp in _SIDES:
        rotations = Rotation.from_matrix(gripper_frame.pose9_to_matrix(poses[:, tcp])[:, :3, :3])
        matrices = Slerp(source_times, rotations)(times).as_matrix()
        out[:, tcp.start + 3 : tcp.start + 6] = matrices[:, :, 0]
        out[:, tcp.start + 6 : tcp.start + 9] = matrices[:, :, 1]
    return out
