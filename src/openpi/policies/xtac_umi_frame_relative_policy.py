"""SE(3) transforms for original 20D or 29D XTac-UMI recordings. See xtac_umi_common for the layout."""

import dataclasses
from typing import Literal

import numpy as np

from openpi import transforms
from openpi.policies.xtac_umi_common import LEFT_GRIPPER
from openpi.policies.xtac_umi_common import LEFT_TCP
from openpi.policies.xtac_umi_common import RIGHT_GRIPPER
from openpi.policies.xtac_umi_common import RIGHT_TCP
from openpi.policies.xtac_umi_common import STATE_DIM
from openpi.policies.xtac_umi_common import XtacUmiInputs
from openpi.policies.xtac_umi_common import XtacUmiOutputs
from openpi.policies.xtac_umi_common import make_xtac_umi_example

__all__ = [
    "G1_STATE_DIM",
    "HEAD_POSE",
    "LEFT_GRIPPER",
    "LEFT_TCP",
    "RIGHT_GRIPPER",
    "RIGHT_TCP",
    "STATE_DIM",
    "XtacUmiFrameAbsolutePoses",
    "XtacUmiFrameRelativePoses",
    "XtacUmiInputs",
    "XtacUmiOutputs",
    "XtacUmiStateActions",
    "make_xtac_umi_example",
]

# xtac_umi_g1 recordings append the headset pose after the two hands.
HEAD_POSE = slice(20, 29)

G1_STATE_DIM = STATE_DIM + 9


@dataclasses.dataclass(frozen=True)
class XtacUmiStateActions(transforms.DataTransformFn):
    """Select the two hands from a 29D G1 recording before frame-relative encoding.

    G1 recordings append a 9D headset pose to the original 20D hand layout.
    ``use_head_pose=False`` drops it, accepting either layout so that a hand-only
    policy still serves on the robot's 20D state. ``use_head_pose=True`` keeps all
    29D and requires them.
    Works on individual samples and on batches used to compute normalization stats.
    """

    use_head_pose: bool = False

    def __call__(self, data: dict) -> dict:
        result = dict(data)
        # Serving a hand-only policy naturally supplies 20D state, so 29D input is
        # accepted there and sliced rather than refused.
        expected_dims = (G1_STATE_DIM,) if self.use_head_pose else (STATE_DIM, G1_STATE_DIM)
        keep = G1_STATE_DIM if self.use_head_pose else STATE_DIM
        for key in ("state", "actions"):
            if key not in data:
                continue
            value = np.asarray(data[key])
            if value.ndim == 0 or value.shape[-1] not in expected_dims:
                raise ValueError(
                    f"XTac-UMI {key} must have dimensions in {expected_dims} with "
                    f"use_head_pose={self.use_head_pose}; got {value.shape}. For 29D xtac_umi_g1 "
                    "recordings, set use_head_pose=False to train the hands only, or True to keep "
                    "the headset pose."
                )
            result[key] = value[..., :keep].copy()
        return result


def _pose_slices(dim: int) -> tuple[slice, ...]:
    """The 9D pose blocks of a per-side-grouped vector: both hands, plus the head when 29D."""
    if dim == STATE_DIM:
        return (LEFT_TCP, RIGHT_TCP)
    if dim == G1_STATE_DIM:
        return (LEFT_TCP, RIGHT_TCP, HEAD_POSE)
    raise ValueError(f"Expected a {STATE_DIM}D or {G1_STATE_DIM}D XTac-UMI vector, got {dim}D")


def _validate_action_representation(value: str) -> None:
    if value not in ("frame_relative", "chunk_relative"):
        raise ValueError(f"action_representation must be 'frame_relative' or 'chunk_relative'; got {value!r}.")


@dataclasses.dataclass(frozen=True)
class XtacUmiFrameRelativePoses(transforms.DataTransformFn):
    """Frame-relative poses: the model sees SE(3) motion, never the Pico world frame.

    Recordings are absolute poses in the Pico world frame, whose origin is reset when
    recording starts and which has nothing to do with a robot base. The state and the
    actions are therefore rewritten relative to an anchor, ``inv(T_anchor) @ T``:

    - ``state_anchor="previous_frame"``: the anchor is the frame 1/30 s earlier, so the
      state is that step's motion. A pose target the model cannot tell forward from
      backward, and pi05's discretized state input carries almost no signal (it repeats
      the same near-identity numbers every frame).
    - ``state_anchor="episode_start"``: the anchor is the episode's first frame, so the
      state says how far the hand has moved and turned since the episode began. Still
      frame-independent (any Pico origin and heading cancels), and it gives the model
      the progress and the absolute position within the episode that the frame-relative
      form cannot.

    The action representation is independent of ``state_anchor``.
    ``frame_relative`` (default) chains targets as ``inv(T_t) @ A_0``,
    ``inv(A_0) @ A_1``, and so on. ``chunk_relative`` uses the current observation
    for every target in the chunk, ``inv(T_t) @ A_k``.

    - ``state`` must be ``[..., 2, D]``: the anchor and the current absolute frame.
      ``DataConfig.previous_state_keys`` supplies the pair (the frame before, or the
      episode's first frame; the loader clamps at the episode start). The transform
      itself is agnostic about which anchor it was given — ``state_anchor`` records
      what the data config asked the loader for.
    - ``actions`` ``[..., H, D]`` are absolute next-frame poses (``action[t]`` is the pose
      at ``t + 1``).
    - Without actions (inference), the current absolute state is stashed under
      ``transforms.INFERENCE_CONTEXT_KEY`` for ``XtacUmiFrameAbsolutePoses``.

    Gripper openings stay absolute in both state and actions. Works on individual
    samples and on batches used to compute normalization stats.
    """

    state_anchor: Literal["previous_frame", "episode_start"] = "episode_start"
    action_representation: Literal["frame_relative", "chunk_relative"] = "frame_relative"

    def __post_init__(self) -> None:
        _validate_action_representation(self.action_representation)

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["state"])
        if state.ndim < 2 or state.shape[-2] != 2:
            raise ValueError(
                f"Frame-relative poses need the anchor and current state, [..., 2, D]; got {state.shape}. "
                "Set previous_state_keys on the data config (training) or send both frames (inference)."
            )
        poses = _pose_slices(state.shape[-1])
        previous, current = state[..., 0, :], state[..., 1, :]

        result = dict(data)
        relative_state = np.array(current, copy=True)
        for pose in poses:
            relative_state[..., pose] = _relative_pose9(previous[..., pose], current[..., pose])
        result["state"] = relative_state

        if "actions" in data:
            actions = np.asarray(data["actions"])
            if actions.shape[-1] != state.shape[-1]:
                raise ValueError(f"actions are {actions.shape[-1]}D but state is {state.shape[-1]}D")
            if self.action_representation == "chunk_relative":
                # Broadcast the current pose across the horizon after converting it to SE(3).
                before = current[..., None, :]
            else:
                # The frame before each action: the current state, then the action before it.
                before = np.concatenate((current[..., None, :], actions[..., :-1, :]), axis=-2)
            relative_actions = np.array(actions, copy=True)
            for pose in poses:
                relative_actions[..., pose] = _relative_pose9(before[..., pose], actions[..., pose])
            result["actions"] = relative_actions
        else:
            result[transforms.INFERENCE_CONTEXT_KEY] = {"absolute_state": current}
        return result


@dataclasses.dataclass(frozen=True)
class XtacUmiFrameAbsolutePoses(transforms.DataTransformFn):
    """Restore absolute targets from ``XtacUmiFrameRelativePoses`` actions.

    Frame-relative decoding chains ``A_0 = T_t @ dT_0``, then ``A_k = A_{k-1} @ dT_k``.
    Chunk-relative decoding uses ``A_k = T_t @ dT_k`` independently for each step.
    Gripper dims pass through. Returns the action dims of the stashed state (20 or 29),
    dropping the model's padding.
    """

    action_representation: Literal["frame_relative", "chunk_relative"] = "frame_relative"

    def __post_init__(self) -> None:
        _validate_action_representation(self.action_representation)

    def __call__(self, data: dict) -> dict:
        if "actions" not in data:
            return data
        result = dict(data)
        context = result.pop(transforms.INFERENCE_CONTEXT_KEY, None)
        if context is None:
            raise ValueError("Frame-relative actions need the absolute state stashed by XtacUmiFrameRelativePoses")
        current = np.asarray(context["absolute_state"])
        dim = current.shape[-1]
        poses = _pose_slices(dim)
        padded = np.asarray(data["actions"])
        if padded.shape[-1] < dim:
            raise ValueError(
                f"Model actions are {padded.shape[-1]}D but the stashed state is {dim}D; "
                "the checkpoint cannot drive this state layout."
            )
        relative = padded[..., :dim]
        actions = np.array(relative, copy=True)
        if self.action_representation == "chunk_relative":
            for pose in poses:
                actions[..., pose] = _compose_pose9(current[..., None, pose], relative[..., pose])
        else:
            pose_before = current
            for k in range(relative.shape[-2]):
                for pose in poses:
                    actions[..., k, pose] = _compose_pose9(pose_before[..., pose], relative[..., k, pose])
                pose_before = actions[..., k, :]
        result["actions"] = actions
        return result


def _rotation_from_6d(r6: np.ndarray) -> np.ndarray:
    """First two rotation-matrix columns -> 3x3 matrix, re-orthonormalized with Gram-Schmidt."""
    first = r6[..., 0:3] / np.linalg.norm(r6[..., 0:3], axis=-1, keepdims=True)
    second = r6[..., 3:6] - np.sum(first * r6[..., 3:6], axis=-1, keepdims=True) * first
    second = second / np.linalg.norm(second, axis=-1, keepdims=True)
    return np.stack((first, second, np.cross(first, second)), axis=-1)


def _relative_pose9(reference: np.ndarray, target: np.ndarray) -> np.ndarray:
    """``inv(T_ref) @ T_target`` for ``[x, y, z, r1..r6]`` poses (broadcasting)."""
    rotation = _rotation_from_6d(reference[..., 3:9])
    rotation_t = np.swapaxes(rotation, -1, -2)
    position = np.einsum("...ij,...j->...i", rotation_t, target[..., :3] - reference[..., :3])
    relative = rotation_t @ _rotation_from_6d(target[..., 3:9])
    return np.concatenate((position, relative[..., :, 0], relative[..., :, 1]), axis=-1)


def _compose_pose9(reference: np.ndarray, relative: np.ndarray) -> np.ndarray:
    """``T_ref @ dT`` for ``[x, y, z, r1..r6]`` poses (broadcasting); inverse of ``_relative_pose9``."""
    rotation = _rotation_from_6d(reference[..., 3:9])
    position = reference[..., :3] + np.einsum("...ij,...j->...i", rotation, relative[..., :3])
    absolute = rotation @ _rotation_from_6d(relative[..., 3:9])
    return np.concatenate((position, absolute[..., :, 0], absolute[..., :, 1]), axis=-1)
