"""Validate chunks and clamp small finger overshoots to Hand 2 URDF limits."""

from importlib.util import find_spec
import logging
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from examples.bi_tianji_wuji.schema import ACTION_KEYS
from examples.bi_tianji_wuji.schema import validate_actions

logger = logging.getLogger(__name__)

# Only model predictions get this margin. Commanded positions keep the URDF bounds.
FINGER_OVERSHOOT_RAD = 0.05


def load_finger_limits() -> dict[str, tuple[float, float]]:
    """Read position bounds from the installed Hand 2 description, by name."""
    spec = find_spec("wuji_retargeting")
    if spec is None or spec.origin is None:
        raise RuntimeError("Chunk checks require wuji_retargeting with the Hand 2 URDF files installed")
    directory = Path(spec.origin).parent / "wuji-description/hand2/body/urdf"
    limits = {}
    for side in ("left", "right"):
        path = directory / f"{side}.urdf"
        for joint in ET.parse(path).getroot().findall("joint"):
            if joint.get("type") != "revolute":
                continue
            name = joint.attrib["name"]
            limit = joint.find("limit")
            if limit is None:
                raise ValueError(f"{path}: missing position limits for {name}")
            lower, upper = float(limit.attrib["lower"]), float(limit.attrib["upper"])
            if name in limits or not np.isfinite([lower, upper]).all() or lower >= upper:
                raise ValueError(f"{path}: duplicate joint or invalid position limits for {name}")
            limits[name] = (lower, upper)
    expected = {key.removesuffix(".pos") for key in ACTION_KEYS[18:]}
    if set(limits) != expected:
        raise ValueError(
            f"Hand 2 URDF joint names mismatch: missing={expected - set(limits)}, extra={set(limits) - expected}"
        )
    return limits


class ChunkLimits:
    def __init__(self, action_keys: tuple[str, ...] = ACTION_KEYS):
        self.action_keys = action_keys
        limits = load_finger_limits()
        bounds = np.asarray([limits[key.removesuffix(".pos")] for key in action_keys[18:]])
        # Round each endpoint once to the same precision as validate_actions.
        self.finger_bounds = bounds.astype(np.float32)
        margin = np.array([-FINGER_OVERSHOOT_RAD, FINGER_OVERSHOOT_RAD])
        self.prediction_bounds = (bounds + margin).astype(np.float32)

    def validate(self, actions: np.ndarray) -> np.ndarray:
        actions = validate_actions(actions)
        fingers = actions[:, 18:]
        lower, upper = self.finger_bounds.T
        allowed_min, allowed_max = self.prediction_bounds.T
        invalid = (fingers < allowed_min) | (fingers > allowed_max)
        if invalid.any():
            step, joint = np.argwhere(invalid)[0]
            raise ValueError(
                f"Chunk rejected: step={step}, {self.action_keys[18 + joint]}={fingers[step, joint]:.6g} rad, "
                f"allowed=[{allowed_min[joint]:.6g}, {allowed_max[joint]:.6g}] rad, "
                f"URDF=[{lower[joint]:.6g}, {upper[joint]:.6g}] rad"
            )
        if ((fingers < lower) | (fingers > upper)).any():
            # Preserve the raw response for RTC frozen-prefix verification.
            actions = actions.copy()
            np.clip(fingers, lower, upper, out=actions[:, 18:])
            delta = np.abs(fingers - actions[:, 18:])
            step, joint = np.unravel_index(delta.argmax(), delta.shape)
            logger.warning(
                "Clipped %d finger targets to URDF limits. Largest correction: step=%d, %s=%.6g -> %.6g rad",
                np.count_nonzero(delta),
                step,
                self.action_keys[18 + joint],
                fingers[step, joint],
                actions[step, 18 + joint],
            )
        return actions
