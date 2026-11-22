"""Absolute 20D XTac-UMI poses rebased onto the robot start TCPs. See xtac_umi_common for the layout."""

import dataclasses

import numpy as np

from openpi import transforms
from openpi.policies.xtac_umi_common import LEFT_GRIPPER
from openpi.policies.xtac_umi_common import LEFT_TCP
from openpi.policies.xtac_umi_common import RIGHT_GRIPPER
from openpi.policies.xtac_umi_common import RIGHT_TCP
from openpi.policies.xtac_umi_common import STATE_DIM
from openpi.policies.xtac_umi_common import XtacUmiInputs
from openpi.policies.xtac_umi_common import XtacUmiOutputs
from openpi.policies.xtac_umi_common import _decode_image
from openpi.policies.xtac_umi_common import _parse_head_valid
from openpi.policies.xtac_umi_common import make_xtac_umi_example

__all__ = [
    "LEFT_GRIPPER",
    "LEFT_TCP",
    "RIGHT_GRIPPER",
    "RIGHT_TCP",
    "STATE_DIM",
    "XtacUmiInputs",
    "XtacUmiOutputs",
    "XtacUmiStateActions",
    "_decode_image",
    "_parse_head_valid",
    "make_xtac_umi_example",
]


@dataclasses.dataclass(frozen=True)
class XtacUmiStateActions(transforms.DataTransformFn):
    """Require the re-based 20D hand layout before delta encoding and normalization.

    Raw 29D and 41D recordings must be re-based onto the robot's start TCPs first.
    The explicit check prevents their headset-relative poses from silently training.
    Works on individual samples and on batches used to compute normalization stats.
    """

    def __call__(self, data: dict) -> dict:
        result = dict(data)
        for key in ("state", "actions"):
            if key not in data:
                continue
            value = np.asarray(data[key])
            if value.ndim == 0 or value.shape[-1] != STATE_DIM:
                hint = ""
                if value.ndim and value.shape[-1] in (29, 41):
                    hint = (
                        " This is a raw 29D or 41D xtac_umi_g1 recording; re-base it first with "
                        "examples/xtac_umi_bi_flexiv_rizon4_rt/rebase_umi_dataset.py."
                    )
                raise ValueError(f"XTac-UMI {key} must be {STATE_DIM}D; got {value.shape}.{hint}")
            result[key] = value.copy()
        return result
