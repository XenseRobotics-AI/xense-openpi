"""Unit tests for the re-based XTac-UMI transforms.

The re-based path trains on data already re-based onto a robot's start TCPs: the
state is the absolute 20D TCP vector and the data config delta-encodes the TCP
dims. Its one path-specific transform is the strict 20D gate; the image adapter,
the output trimmer and the dim slices are shared and tested in
`xtac_umi_common_test.py`. What is pinned here is that this module keeps
exporting them under their original names, and that the gate refuses raw
recordings instead of silently training headset-relative poses.
"""

import numpy as np
import pytest

from openpi.policies import xtac_umi_common
from openpi.policies import xtac_umi_frame_relative_policy as frame_relative
from openpi.policies import xtac_umi_policy
from openpi.training import config as _config
import openpi.transforms as _transforms

# The shipped absolute-state config: trained on data re-based onto the arms' start TCPs.
_REBASED_EXAMPLE_CONFIG = "pi05_base_xtac_umi_g1_pick_place_fwd04_1120_h100"


def _example(*, with_head: bool = False, with_actions: bool = False) -> dict:
    example = xtac_umi_policy.make_xtac_umi_example()
    if with_head:
        example["images"]["head"] = np.random.randint(256, size=(3, 224, 224), dtype=np.uint8)
    if with_actions:
        example["actions"] = np.zeros((10, xtac_umi_policy.STATE_DIM))
    return example


# ---- module surface ---------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "LEFT_GRIPPER",
        "LEFT_TCP",
        "RIGHT_GRIPPER",
        "RIGHT_TCP",
        "STATE_DIM",
        "XtacUmiInputs",
        "XtacUmiOutputs",
        "_decode_image",
        "_parse_head_valid",
        "make_xtac_umi_example",
    ],
)
def test_shared_names_are_re_exported(name):
    """Configs and deployment code import these from `xtac_umi_policy`; they must not move."""
    assert getattr(xtac_umi_policy, name) is getattr(xtac_umi_common, name)


def test_layout_constants_are_the_per_side_grouped_slices():
    assert slice(0, 9) == xtac_umi_policy.LEFT_TCP
    assert slice(9, 10) == xtac_umi_policy.LEFT_GRIPPER
    assert slice(10, 19) == xtac_umi_policy.RIGHT_TCP
    assert slice(19, 20) == xtac_umi_policy.RIGHT_GRIPPER
    assert xtac_umi_policy.STATE_DIM == 20


def test_the_two_paths_have_their_own_state_actions_gate():
    """The norm-stats whitelist lists both; one must not shadow the other."""
    assert xtac_umi_policy.XtacUmiStateActions is not frame_relative.XtacUmiStateActions


def test_fixed_reference_relative_actions_are_gone():
    assert not hasattr(xtac_umi_policy, "XtacUmiRelativeActions")
    assert not hasattr(xtac_umi_policy, "XtacUmiAbsoluteActions")


# ---- the strict re-based 20D gate ------------------------------------------


@pytest.mark.parametrize("dims", [29, 41])
def test_raw_recording_is_rejected_with_a_rebase_hint(dims):
    """Raw G1 recordings must be re-based into the robot frame before training."""
    state_actions = xtac_umi_policy.XtacUmiStateActions()

    with pytest.raises(ValueError, match="rebase_umi_dataset"):
        state_actions({"state": np.zeros(dims)})
    with pytest.raises(ValueError, match="rebase_umi_dataset"):
        state_actions({"state": np.zeros(20), "actions": np.zeros((4, dims))})


@pytest.mark.parametrize("dims", [19, 21, 28, 30, 40, 42])
def test_state_actions_reject_unexpected_recording_layout(dims):
    with pytest.raises(ValueError, match="must be 20D"):
        xtac_umi_policy.XtacUmiStateActions()({"state": np.zeros(dims)})


def test_state_actions_pass_20d_through_as_a_copy():
    sample = {"state": np.arange(20, dtype=np.float32), "actions": np.ones((3, 20), dtype=np.float32)}
    result = xtac_umi_policy.XtacUmiStateActions()(sample)

    np.testing.assert_array_equal(result["state"], sample["state"])
    np.testing.assert_array_equal(result["actions"], sample["actions"])
    # Later delta transforms write in place; the caller's arrays must not be touched.
    assert result["state"] is not sample["state"]
    assert result["actions"] is not sample["actions"]


def test_state_actions_accept_a_20d_batch():
    sample = {"state": np.zeros((4, 20), dtype=np.float32), "actions": np.zeros((4, 3, 20), dtype=np.float32)}
    result = xtac_umi_policy.XtacUmiStateActions()(sample)

    assert result["state"].shape == (4, 20)
    assert result["actions"].shape == (4, 3, 20)


def test_state_actions_reject_a_raw_recording_batch():
    with pytest.raises(ValueError, match="must be 20D"):
        xtac_umi_policy.XtacUmiStateActions()({"state": np.zeros((4, 29), dtype=np.float32)})


# ---- data config wiring (needs the two-class data configs) -----------------


def test_data_config_wires_the_xtac_umi_transforms():
    """The shipped example config must resolve to these transforms, not BiFlexiv's."""
    train_config = _config.get_config(_REBASED_EXAMPLE_CONFIG)
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)

    input_types = [type(t) for t in data_config.data_transforms.inputs]
    output_types = [type(t) for t in data_config.data_transforms.outputs]
    # The 20D layout check runs first, before delta encoding and normalization.
    assert input_types[0] is xtac_umi_policy.XtacUmiStateActions
    assert xtac_umi_common.XtacUmiInputs in input_types
    assert xtac_umi_common.XtacUmiOutputs in output_types
    # The re-based config trains the absolute TCP state, so the delta pair must be wired too.
    assert _transforms.DeltaActions in input_types
    assert _transforms.AbsoluteActions in output_types


def test_data_config_repack_tracks_use_head_camera():
    """The head column is requested only when the flag asks for it."""
    train_config = _config.get_config(_REBASED_EXAMPLE_CONFIG)

    def repack_images(*, use_head_camera: bool) -> dict:
        data = _config.LeRobotXtacUmiRebasedDataConfig(
            repo_id=train_config.data.repo_id, use_head_camera=use_head_camera
        )
        config = data.create(train_config.assets_dirs, train_config.model)
        return config.repack_transforms.inputs[0].structure["images"]

    assert set(repack_images(use_head_camera=False)) == {"left_wrist", "right_wrist"}
    assert set(repack_images(use_head_camera=True)) == {"head", "left_wrist", "right_wrist"}


def test_data_config_head_valid_requires_head_camera(tmp_path):
    factory = _config.LeRobotXtacUmiRebasedDataConfig(head_valid_key="observation.head_valid")
    with pytest.raises(ValueError, match="head_valid_key requires use_head_camera=True"):
        factory.create(tmp_path, _config.pi0_config.Pi0Config(pi05=True))


def test_rebased_pipeline_round_trip_and_stats_match(tmp_path, monkeypatch):
    """Re-based 20D data: training deltas, parquet normalization and the output inverse agree."""
    from scripts import compute_norm_stats

    monkeypatch.setattr(_config.ModelTransformFactory, "__call__", lambda self, model: _transforms.Group())
    factory = _config.LeRobotXtacUmiRebasedDataConfig(
        use_head_camera=True,
        head_camera_key="observation.images.head_left",
    )
    config = factory.create(tmp_path, _config.pi0_config.Pi0Config(pi05=True))
    assert config.repack_transforms.inputs[0].structure["images"]["head"] == "observation.images.head_left"
    state = np.arange(20, dtype=np.float32)
    actions = np.stack([state + 1, state + 2])
    sample = _example(with_head=True)
    sample.update(state=state, actions=actions)
    trained = _transforms.compose(config.data_transforms.inputs)(sample)
    assert trained["state"].shape == (20,)
    assert trained["actions"].shape == (2, 20)
    # TCP dims are deltas against the current state; the two gripper dims stay absolute.
    np.testing.assert_array_equal(trained["actions"][0, xtac_umi_policy.LEFT_TCP], np.ones(9))
    np.testing.assert_array_equal(trained["actions"][1, xtac_umi_policy.RIGHT_TCP], np.full(9, 2.0))
    np.testing.assert_array_equal(trained["actions"][:, [9, 19]], actions[:, [9, 19]])
    stats_batch = _transforms.compose(compute_norm_stats._state_action_transforms(config.data_transforms.inputs))(
        {"state": state[None], "actions": actions[None]}
    )
    np.testing.assert_array_equal(stats_batch["state"][0], trained["state"])
    np.testing.assert_array_equal(stats_batch["actions"][0], trained["actions"])
    restored = _transforms.compose(config.data_transforms.outputs)(trained)
    np.testing.assert_allclose(restored["actions"], actions)
    # Delta transforms must not mutate the caller's recording.
    np.testing.assert_array_equal(sample["actions"], actions)
