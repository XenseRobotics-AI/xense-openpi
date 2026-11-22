"""Shared layout, model inputs and outputs for XTac-UMI bimanual datasets.

XTac-UMI data is collected with the handheld ``bi_taccap_gripper`` rig (see the
``xense-taccap-lerobot`` repo): two TacCap grippers, each tracked by a Pico4
tracker, with a wrist camera and tactile sensors per side. There is no arm, so
there is no third-person view and no robot base frame.

Both XTac-UMI policy paths build on this module:

- ``xtac_umi_policy``: recordings re-based onto a robot's start TCPs, absolute 20D
  state, delta-encoded TCP actions.
- ``xtac_umi_frame_relative_policy``: recordings kept in the Pico world frame, 20D
  or 29D, with every pose expressed relative to an anchor frame.

What the two paths share lives here: the per-side-grouped dim slices, the image /
``head_valid`` adapter that fills the model's slots, and the output trimmer. How
state and actions are expressed is exactly what differs between them, so those
transforms stay in their own module.

The 20D model layout follows the recording rig's feature order verbatim
(``BiTaccapGripper.observation_features``, which emits per side in turn)::

    [ left_tcp.x, left_tcp.y, left_tcp.z, left_tcp.r1..r6,      # dims 0-8
      left_gripper.pos,                                         # dim  9
      right_tcp.x, right_tcp.y, right_tcp.z, right_tcp.r1..r6,  # dims 10-18
      right_gripper.pos ]                                       # dim  19

Deploying onto a bimanual Flexiv reads the same 20D vector in the same order —
``examples/xtac_umi_bi_flexiv_rizon4_rt`` assembles it per-side-grouped from the
driver's named keys, so no dim regrouping happens anywhere in this repo.

The 6D rotation (r1-r6) is the first two COLUMNS of the rotation matrix ("On the
Continuity of Rotation Representations in Neural Networks"), matching both the
recording rig and the Flexiv driver. It is already continuous, so these
transforms pass rotations through untouched.
"""

import dataclasses
from typing import ClassVar

import einops
import numpy as np
import torch

from openpi import transforms

# Per-side-grouped dim slices, shared with the data configs' delta-action mask.
LEFT_TCP = slice(0, 9)
LEFT_GRIPPER = slice(9, 10)
RIGHT_TCP = slice(10, 19)
RIGHT_GRIPPER = slice(19, 20)

STATE_DIM = 20


def make_xtac_umi_example() -> dict:
    """A random input example in the XTac-UMI wrist-only observation format."""
    return {
        "state": np.ones((STATE_DIM,)),
        "images": {
            "left_wrist": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
            "right_wrist": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
        },
        "prompt": "do something",
    }


@dataclasses.dataclass(frozen=True)
class XtacUmiInputs(transforms.DataTransformFn):
    """Model inputs for XTac-UMI bimanual data.

    Expected inputs:
    - ``images``: dict[name, img], each ``[channel, height, width]``. Both wrist
      cameras are required. ``head`` is required when ``use_head_camera`` is
      enabled and the sample's ``head_valid`` is true or absent.
    - ``head_valid``: optional bool or numeric 0/1 scalar. A false value masks
      the head view for this sample, even if a placeholder image was supplied.
    - ``state``: passed through as an array; the path-specific transform that runs
      before this one has already put it in the layout the model was trained on
      (``[20]`` re-based, or the frame-relative form, see
      ``xtac_umi_frame_relative_policy``).
    - ``actions``: ``[action_horizon, D]`` (training only).

    The handheld rig has no third-person camera, so by default the model's
    ``base_0_rgb`` slot gets a black image with ``image_mask=False`` — the model
    is told the slot is empty rather than being fed a meaningless frame. Benches
    that do have a head view can set ``use_head_camera`` to fill and unmask it.
    """

    # Both wrist cameras are always required.
    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = ("left_wrist", "right_wrist")
    # Accepted for client compatibility; consumed only when use_head_camera is True.
    OPTIONAL_CAMERAS: ClassVar[tuple[str, ...]] = ("head",)

    # Enable the head view for samples with a valid head frame.
    use_head_camera: bool = False

    def __call__(self, data: dict) -> dict:
        in_images = data["images"]
        unexpected = set(in_images) - set(self.EXPECTED_CAMERAS) - set(self.OPTIONAL_CAMERAS)
        if unexpected:
            raise ValueError(f"Unexpected cameras {tuple(sorted(unexpected))}; got {tuple(in_images)}")

        missing = set(self.EXPECTED_CAMERAS) - set(in_images)
        if missing:
            raise ValueError(f"Missing required wrist cameras {tuple(sorted(missing))}; got {tuple(in_images)}")

        head_valid = self.use_head_camera and _parse_head_valid(data.get("head_valid", True))
        left_wrist = _decode_image(in_images["left_wrist"])
        right_wrist = _decode_image(in_images["right_wrist"])

        if head_valid:
            head = in_images.get("head")
            if head is None:
                raise ValueError(f"use_head_camera=True but no 'head' image; got {tuple(in_images)}")
            base_image = _decode_image(head)
        else:
            base_image = np.zeros_like(left_wrist)

        inputs = {
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": left_wrist,
                "right_wrist_0_rgb": right_wrist,
            },
            "image_mask": {
                "base_0_rgb": np.bool_(head_valid),
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
            },
            "state": np.asarray(data["state"]),
        }

        # Actions are only present during training.
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class XtacUmiOutputs(transforms.DataTransformFn):
    """Model outputs for XTac-UMI bimanual data.

    Trims the model's padded action dim back to the rig's layout: ``action_dim``
    dims of the model's output, 20 by default. The frame-relative path passes 29
    when it kept the headset pose. The 6D rotation needs no conversion.
    """

    action_dim: int = STATE_DIM

    def __call__(self, data: dict) -> dict:
        # Trailing dims are the action dims, so this is ``[:, :action_dim]`` for the
        # ``[action_horizon, dim]`` outputs ``Policy.infer`` produces, and stays
        # correct for a batched ``[batch, action_horizon, dim]`` output.
        return {"actions": np.asarray(data["actions"])[..., : self.action_dim]}


def _decode_image(img) -> np.ndarray:
    """Normalize image dtype/layout: float [0,1] -> uint8, and CHW -> HWC."""
    img = np.asarray(img)
    if np.issubdtype(img.dtype, np.floating):
        img = (255 * img).astype(np.uint8)
    return einops.rearrange(img, "c h w -> h w c")


def _parse_head_valid(value) -> bool:
    # LeRobot returns primitive Parquet values as zero-dimensional Torch tensors.
    if isinstance(value, torch.Tensor) and value.ndim == 0:
        value = value.item()
    if not np.isscalar(value) or np.asarray(value).dtype.kind not in "buif" or value not in (0, 1):
        raise ValueError(f"head_valid must be a bool or a numeric scalar equal to 0 or 1; got {value!r}")
    return bool(value)
