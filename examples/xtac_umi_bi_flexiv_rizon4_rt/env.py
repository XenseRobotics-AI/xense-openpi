"""OpenPI environment for XTac-UMI inference on a BiFlexiv Rizon4 RT robot.

State/action format (20D, XTac-UMI per-side-grouped order — see ``real_env.py``)::

    [left_tcp.x/y/z/r1-r6 (0-8), left_gripper.pos (9),
     right_tcp.x/y/z/r1-r6 (10-18), right_gripper.pos (19)]

Both policies expect the same per-side order and absolute TCP poses on the wire.

With ``send_previous_state`` the observation's state is ``[2, 20]``: an anchor
frame, then the current one. The anchor is the previous observation
(``state_anchor="previous_frame"``) or the state right after the reset
(``state_anchor="episode_start"``, fixed for the whole episode). Checkpoints served
with ``xtac_umi_policy: frame_relative`` need it — the model sees the motion between
the two frames — and it is assembled here, on every observation, because brokers only
call the policy every few steps (and RTC from a background thread), so the policy side
never sees consecutive frames. After ``reset()`` the first observation pairs the state
with itself, as training does at an episode's first frame.
"""

from typing import Literal, override

import einops
from lerobot.robots.bi_flexiv_rizon4_rt.config_bi_flexiv_rizon4_rt import BiFlexivRizon4RTConfig
from lerobot.utils.robot_utils import get_logger
import numpy as np
from xense_client import image_tools
from xense_client.runtime import environment as _environment

from examples.xtac_umi_bi_flexiv_rizon4_rt.real_env import STATE_KEYS
from examples.xtac_umi_bi_flexiv_rizon4_rt.real_env import XtacUmiBiFlexivRizon4RTRealEnv
from examples.xtac_umi_bi_flexiv_rizon4_rt.real_env import required_camera_names

logger = get_logger("XtacUmiBiFlexivRizon4RTEnv")

# The anchors a frame-relative checkpoint can be trained with; the server advertises
# which one in its metadata (state_anchor) and main.py passes it through.
STATE_ANCHORS = ("previous_frame", "episode_start")


class XtacUmiBiFlexivRizon4RTEnvironment(_environment.Environment):
    """OpenPI environment exposing 20D XTac-UMI-ordered obs/actions.

    Same obs/action decoupling as examples/bi_flexiv_rizon4_rt: get_observation()
    reads cameras + robot state fresh, and apply_action() only sends a target pose
    — no observation read. The outer runtime loop owns obs scheduling.

    Camera name mapping (real -> policy):
        left_wrist  -> left_wrist
        right_wrist -> right_wrist
        head        -> head (when enabled)
    """

    def __init__(
        self,
        robot_config: BiFlexivRizon4RTConfig,
        *,
        render_height: int = 224,
        render_width: int = 224,
        setup_robot: bool = True,
        use_head_camera: bool = False,
        send_previous_state: bool = False,
        state_anchor: Literal["previous_frame", "episode_start"] = "previous_frame",
    ) -> None:
        if state_anchor not in STATE_ANCHORS:
            raise ValueError(f"state_anchor must be one of {STATE_ANCHORS}, got {state_anchor!r}")
        self._env = XtacUmiBiFlexivRizon4RTRealEnv(
            robot_config, setup_robot=setup_robot, use_head_camera=use_head_camera
        )
        self._camera_names = required_camera_names(use_head_camera=use_head_camera)
        self._render_height = render_height
        self._render_width = render_width
        self._send_previous_state = send_previous_state
        self._state_anchor = state_anchor
        self._previous_state: np.ndarray | None = None

    @override
    def reset(self) -> None:
        # The anchor of a new episode is the state after this reset, so a frame
        # carried over from the previous episode must not survive it.
        self._env.reset()
        self._previous_state = None

    @override
    def is_episode_complete(self) -> bool:
        return False

    @property
    def rt_moving(self) -> bool:
        """True while a reset trajectory prevents either arm from accepting TCP targets."""
        return self._env.robot.rt_moving

    @override
    def get_observation(self) -> dict:
        raw_obs = self._env.get_observation()
        raw_images = raw_obs["images"]
        images = {}
        for camera in self._camera_names:
            frame = raw_images.get(camera)
            if frame is None:
                raise RuntimeError(
                    f"Required camera frame {camera!r} is missing. Received camera keys {tuple(raw_images)}."
                )
            resized = image_tools.resize_with_pad(
                np.expand_dims(frame, axis=0), self._render_height, self._render_width
            )[0]
            # (H, W, C) -> (C, H, W) for OpenPI policy input.
            images[camera] = einops.rearrange(resized, "h w c -> c h w")

        # Fail fast on a malformed state vector: a bad read would otherwise reach
        # the driver as a large, hard-to-debug arm motion.
        state = np.asarray(raw_obs["qpos"], dtype=np.float32)
        if state.shape != (len(STATE_KEYS),) or not np.all(np.isfinite(state)):
            raise RuntimeError(f"Invalid state: shape={state.shape}, finite={np.all(np.isfinite(state))}")
        if self._send_previous_state:
            if self._state_anchor == "episode_start":
                # The training anchor is the episode's first frame, so hold this one.
                if self._previous_state is None:
                    self._previous_state = state
                previous = self._previous_state
            else:
                previous = state if self._previous_state is None else self._previous_state
                self._previous_state = state
            state = np.stack((previous, state))
        return {"state": state, "images": images}

    @override
    def apply_action(self, action: dict) -> None:
        # Validate before sending: the RT driver executes this verbatim.
        actions = np.asarray(action["actions"], dtype=np.float32)
        if actions.shape != (len(STATE_KEYS),):
            raise ValueError(f"Expected one 20D action, got {actions.shape}")
        if not np.all(np.isfinite(actions)):
            raise ValueError("Refusing to execute an action containing NaN or Inf")
        logger.debug(f"action: {dict(zip(STATE_KEYS, actions, strict=True))}")
        # Pure send — no observation read. The outer loop owns obs scheduling.
        self._env.send_action(actions)

    def disconnect(self) -> None:
        self._env.disconnect()
