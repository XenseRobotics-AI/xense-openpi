"""Unit tests for the transforms both XTac-UMI policy paths share.

The layout is the whole contract here: the recording rig, the data configs' delta
mask and the Flexiv deployment example all have to agree on which of the 20 dims
is which, and an off-by-nine between them is silent — it trains and it runs, it
just moves the wrong arm. These tests pin the agreement.
"""

import numpy as np
import pytest
import torch

from openpi.policies import xtac_umi_common
import openpi.transforms as _transforms


def _example(*, with_head: bool = False, with_actions: bool = False) -> dict:
    example = xtac_umi_common.make_xtac_umi_example()
    if with_head:
        example["images"]["head"] = np.random.randint(256, size=(3, 224, 224), dtype=np.uint8)
    if with_actions:
        example["actions"] = np.zeros((10, xtac_umi_common.STATE_DIM))
    return example


def test_inputs_mask_base_slot_by_default():
    """No head camera: base_0_rgb is a black image the model is told to ignore."""
    result = xtac_umi_common.XtacUmiInputs()(_example())

    assert set(result["image"]) == {"base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"}
    assert result["image_mask"]["base_0_rgb"] == np.False_
    assert result["image_mask"]["left_wrist_0_rgb"] == np.True_
    assert result["image_mask"]["right_wrist_0_rgb"] == np.True_
    # Black, and the same shape as a real frame so the model sees a consistent slot.
    assert not result["image"]["base_0_rgb"].any()
    assert result["image"]["base_0_rgb"].shape == result["image"]["left_wrist_0_rgb"].shape


def test_inputs_use_head_camera_fills_and_unmasks_base_slot():
    result = xtac_umi_common.XtacUmiInputs(use_head_camera=True)(_example(with_head=True))

    assert result["image_mask"]["base_0_rgb"] == np.True_
    assert result["image"]["base_0_rgb"].any()


def test_inputs_head_camera_ignored_unless_enabled():
    """A client may send `head` for compatibility; it must not leak into the slot."""
    sample = _example()
    sample["images"]["head"] = None
    sample["head_valid"] = "invalid unless ignored"
    result = xtac_umi_common.XtacUmiInputs()(sample)

    assert result["image_mask"]["base_0_rgb"] == np.False_
    assert not result["image"]["base_0_rgb"].any()


@pytest.mark.parametrize("head_valid", [True, 1, 1.0, np.True_, np.int64(1), torch.tensor(1, dtype=torch.bool)])
def test_inputs_require_and_use_valid_head(head_valid):
    transform = xtac_umi_common.XtacUmiInputs(use_head_camera=True)
    sample = _example()
    sample["head_valid"] = head_valid
    with pytest.raises(ValueError, match="use_head_camera=True but no 'head' image"):
        transform(sample)

    head = np.full((3, 224, 224), 128, dtype=np.uint8)
    sample["images"]["head"] = head
    result = transform(sample)
    assert result["image_mask"]["base_0_rgb"] is np.True_
    np.testing.assert_array_equal(result["image"]["base_0_rgb"], head.transpose(1, 2, 0))


@pytest.mark.parametrize("placeholder", [{}, {"head": None}, {"head": np.zeros(2)}, {"head": np.ones((3, 2, 2))}])
def test_inputs_skip_invalid_head_frames(placeholder):
    sample = _example()
    sample["head_valid"] = 0
    sample["images"].update(placeholder)
    result = xtac_umi_common.XtacUmiInputs(use_head_camera=True)(sample)

    assert result["image_mask"]["base_0_rgb"] is np.False_
    np.testing.assert_array_equal(result["image"]["base_0_rgb"], np.zeros_like(result["image"]["left_wrist_0_rgb"]))


def test_inputs_stack_head_validity_per_sample():
    transform = xtac_umi_common.XtacUmiInputs(use_head_camera=True)
    samples = [dict(_example(with_head=True), head_valid=torch.tensor(value)) for value in (0, 1)]
    masks = np.stack([transform(sample)["image_mask"]["base_0_rgb"] for sample in samples])

    assert masks.dtype == np.bool_
    np.testing.assert_array_equal(masks, [False, True])


@pytest.mark.parametrize(
    "head_valid",
    [0.5, 2, "1", None, 1 + 0j, [1], np.array(1), np.array([1]), torch.tensor([1]), torch.tensor(0.5)],
)
def test_inputs_reject_invalid_head_valid_scalars(head_valid):
    with pytest.raises(ValueError, match="head_valid must be a bool or a numeric scalar equal to 0 or 1"):
        xtac_umi_common.XtacUmiInputs(use_head_camera=True)(dict(_example(with_head=True), head_valid=head_valid))


def test_inputs_reject_missing_wrist_and_missing_head():
    example = _example()
    del example["images"]["left_wrist"]
    with pytest.raises(ValueError, match="Missing required wrist cameras"):
        xtac_umi_common.XtacUmiInputs()(example)

    with pytest.raises(ValueError, match="use_head_camera=True but no 'head' image"):
        xtac_umi_common.XtacUmiInputs(use_head_camera=True)(_example())

    example = _example()
    example["images"]["belly"] = np.zeros((3, 224, 224), dtype=np.uint8)
    with pytest.raises(ValueError, match="Unexpected cameras"):
        xtac_umi_common.XtacUmiInputs()(example)


def test_inputs_convert_images_to_hwc_uint8():
    example = _example()
    example["images"]["left_wrist"] = np.ones((3, 224, 224), dtype=np.float32)
    result = xtac_umi_common.XtacUmiInputs()(example)

    assert result["image"]["left_wrist_0_rgb"].shape == (224, 224, 3)
    assert result["image"]["left_wrist_0_rgb"].dtype == np.uint8
    assert result["image"]["left_wrist_0_rgb"].max() == 255


def test_inputs_pass_rotations_through_untouched():
    """6D rotation is already continuous, so nothing may rewrite the state."""
    example = _example(with_actions=True)
    example["state"] = np.arange(xtac_umi_common.STATE_DIM, dtype=np.float32)
    result = xtac_umi_common.XtacUmiInputs()(example)

    np.testing.assert_array_equal(result["state"], example["state"])
    np.testing.assert_array_equal(result["actions"], example["actions"])


@pytest.mark.parametrize("dim", [20, 29])
def test_inputs_pass_the_frame_relative_two_frame_state_through(dim):
    """The frame-relative path rewrites the state after this adapter, not inside it."""
    example = _example()
    example["state"] = np.arange(2 * dim, dtype=np.float32).reshape(2, dim)
    result = xtac_umi_common.XtacUmiInputs()(example)

    np.testing.assert_array_equal(result["state"], example["state"])


def test_outputs_trim_padded_action_dim():
    padded = np.random.rand(10, 32)
    result = xtac_umi_common.XtacUmiOutputs()({"actions": padded})

    assert result["actions"].shape == (10, xtac_umi_common.STATE_DIM)
    np.testing.assert_array_equal(result["actions"], padded[:, : xtac_umi_common.STATE_DIM])


def test_outputs_default_to_the_20d_layout():
    assert xtac_umi_common.XtacUmiOutputs().action_dim == 20
    assert xtac_umi_common.XtacUmiOutputs().action_dim == xtac_umi_common.STATE_DIM


@pytest.mark.parametrize("action_dim", [20, 29])
def test_outputs_trim_to_the_requested_action_dim(action_dim):
    """The frame-relative path keeps the headset pose, so it trims to 29D instead."""
    padded = np.random.rand(10, 32)
    result = xtac_umi_common.XtacUmiOutputs(action_dim=action_dim)({"actions": padded})

    assert result["actions"].shape == (10, action_dim)
    np.testing.assert_array_equal(result["actions"], padded[:, :action_dim])


@pytest.mark.parametrize("action_dim", [20, 29])
def test_outputs_trim_the_trailing_dim_of_a_batched_output(action_dim):
    """`Policy.infer` hands over [horizon, dim]; a batched output must trim the same way."""
    padded = np.random.rand(3, 10, 32)
    result = xtac_umi_common.XtacUmiOutputs(action_dim=action_dim)({"actions": padded})

    assert result["actions"].shape == (3, 10, action_dim)
    np.testing.assert_array_equal(result["actions"], padded[..., :action_dim])


def test_delta_mask_matches_the_per_side_grouped_layout():
    """TCP dims delta-encoded, both gripper dims absolute — at 9 and 19, not 18/19."""
    mask = _transforms.make_bool_mask(9, -1, 9, -1)

    assert len(mask) == xtac_umi_common.STATE_DIM
    absolute = [index for index, is_delta in enumerate(mask) if not is_delta]
    assert absolute == [9, 19]
    assert all(mask[xtac_umi_common.LEFT_TCP])
    assert all(mask[xtac_umi_common.RIGHT_TCP])
    assert not any(mask[xtac_umi_common.LEFT_GRIPPER])
    assert not any(mask[xtac_umi_common.RIGHT_GRIPPER])
