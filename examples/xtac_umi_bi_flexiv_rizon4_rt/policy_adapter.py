"""Websocket-boundary adapter between Flexiv execution and the XTac-UMI policy server.

On forward-04, frame-relative policies use the recording gripper's axes. The client converts
the anchor, current state and absolute RTC prefix to those axes, then returns
the server's absolute targets in Flexiv axes. Rebased policies use Flexiv
axes throughout.
"""

from collections.abc import Mapping
from typing import Any, override

import numpy as np
from xense_client import base_policy as _base_policy

from examples.xtac_umi_bi_flexiv_rizon4_rt import gripper_frame

_WRIST_CAMERAS = ("left_wrist", "right_wrist")

# Columns are the mirrored-v1 gripper axes in the forward-04 Flexiv TCP frame.
# Both hands use the same rotation. The recording already includes the left-hand flip.
_UMI_AXES_IN_FLEXIV = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float32)


def _change_basis(frames: np.ndarray, basis: np.ndarray, *, name: str) -> np.ndarray:
    """Change both TCP orientations while keeping world positions and gripper openings."""
    if frames.ndim != 2 or frames.shape[1] != 20:
        raise ValueError(f"Expected {name} shaped [N, 20], got {frames.shape}")
    if name == "state" and len(frames) != 2:
        raise ValueError(f"Expected state shaped [2, 20], got {frames.shape}")
    if name == "actions" and len(frames) == 0:
        raise ValueError("Expected at least one target in actions")
    if frames.dtype.kind != "f" or not np.all(np.isfinite(frames)):
        raise ValueError(f"{name} must contain finite floating-point values")

    # The RTC prefix can be a view into the broker's live queue.
    converted = frames.copy()
    for tcp in (slice(0, 9), slice(10, 19)):
        matrix = gripper_frame.pose9_to_matrix(frames[:, tcp])
        matrix[:, :3, :3] = matrix[:, :3, :3] @ basis
        converted[:, tcp] = gripper_frame.matrix_to_pose9(matrix)
    return converted


class XtacUmiPolicyAdapter(_base_policy.BasePolicy):
    """Send the policy server only what an XTac-UMI checkpoint consumes.

    Requests carry one or two 20D frames, both wrist cameras, an optional head view,
    and the prompt. Responses are trimmed to the action chunk and timing metadata.
    """

    def __init__(
        self,
        inner: _base_policy.BasePolicy,
        *,
        prompt: str | None = None,
        use_head_camera: bool = False,
        convert_tcp_axes: bool = False,
    ) -> None:
        self._inner = inner
        self._prompt = prompt
        self._camera_names = (*_WRIST_CAMERAS, "head") if use_head_camera else _WRIST_CAMERAS
        self._convert_tcp_axes = convert_tcp_axes

    @override
    def infer(self, obs: dict, **kwargs) -> dict:
        images = obs.get("images")
        if not isinstance(images, Mapping):
            raise ValueError("Observation must contain an 'images' mapping")
        missing = tuple(camera for camera in self._camera_names if images.get(camera) is None)
        if missing:
            raise ValueError(f"Missing required camera frames {missing}. Received camera keys {tuple(images)}.")

        state = np.asarray(obs["state"])
        if self._convert_tcp_axes:
            state = _change_basis(state, _UMI_AXES_IN_FLEXIV, name="state")

        server_obs: dict[str, Any] = {
            "state": state,
            "images": {camera: np.asarray(images[camera]) for camera in self._camera_names},
        }
        prompt = obs.get("prompt", self._prompt)
        if prompt is not None:
            server_obs["prompt"] = prompt

        server_kwargs = dict(kwargs)
        previous = server_kwargs.get("prev_chunk_left_over")
        if previous is not None:
            previous = np.asarray(previous)
            if self._convert_tcp_axes:
                previous = _change_basis(previous, _UMI_AXES_IN_FLEXIV, name="prev_chunk_left_over")
            server_kwargs["prev_chunk_left_over"] = previous

        result = self._inner.infer(server_obs, **server_kwargs)
        if "actions" not in result:
            raise ValueError(f"Policy response is missing 'actions'; got keys {tuple(result)}")

        actions = np.asarray(result["actions"])
        if self._convert_tcp_axes:
            actions = _change_basis(actions, _UMI_AXES_IN_FLEXIV.T, name="actions")

        # Only action chunks and scalar/dict timing metadata should reach the action
        # broker. In particular drop model-space `actions_original` and the
        # array-valued server `state`, which are not executable actions.
        trimmed = {"actions": actions}
        for key in ("server_timing", "policy_timing"):
            if key in result:
                trimmed[key] = result[key]
        return trimmed

    @override
    def reset(self) -> None:
        self._inner.reset()

    @override
    def warmup(self, obs: dict) -> None:
        # Brokers in this repository warm up through infer(). Keeping this a no-op
        # avoids a second, subtly different request path.
        return None
