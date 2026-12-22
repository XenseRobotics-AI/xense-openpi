"""Guards for the two XTac-UMI data config factories.

The data factory and action representation determine how a checkpoint encodes
actions. These tests pin both pipelines, the head-view wiring they share, and
the retired name that must stay rejected.
"""

from __future__ import annotations

import dataclasses

import pytest

import openpi.policies.xtac_umi_frame_relative_policy as xtac_umi_frame_relative_policy
import openpi.policies.xtac_umi_policy as xtac_umi_policy
import openpi.training.config as _config
import openpi.training.registry as _registry
import openpi.training.yaml_loader as _yaml_loader
import openpi.transforms as _transforms

_REBASED_EXAMPLES = (
    "pi05_base_xtac_umi_g1_pick_place_fwd04_1120_h100",
    "pi05_base_xtac_umi_g1_pick_place_fwd04_head_1211_h100",
    "pi05_base_xtac_umi_g1_pick_place_fwd04_plus_real_1120_h100",
    "pi05_base_xtac_umi_g1_pick_place_fwd04_plus_real_head_1120_h100",
)
_FRAME_RELATIVE_EXAMPLES = (
    ("pi05_base_xtac_umi_g1_pick_place_frame_relative_1211_h100", 20),
    ("pi05_base_xtac_umi_g1_pick_place_frame_relative_1219_h100", 50),
)

_FACTORIES = (
    _config.LeRobotXtacUmiRebasedDataConfig,
    _config.LeRobotXtacUmiFrameRelativeDataConfig,
)


@pytest.fixture(autouse=True)
def _no_model_transforms(monkeypatch):
    """Model transforms are shared and unchanged; keep these tests offline and fast."""
    monkeypatch.setattr(_config.ModelTransformFactory, "__call__", lambda self, model: _transforms.Group())


@pytest.fixture
def model_config():
    return _config.pi0_config.Pi0Config(pi05=True, action_horizon=20)


def test_rebased_keeps_the_absolute_state_pipeline(tmp_path, model_config):
    """The re-based factory is the 20D absolute-state pipeline, unchanged."""
    factory = _config.LeRobotXtacUmiRebasedDataConfig(repo_id="Xense/demo")
    data_config = factory.create(tmp_path, model_config)

    assert [type(t) for t in data_config.data_transforms.inputs] == [
        xtac_umi_policy.XtacUmiStateActions,
        xtac_umi_policy.XtacUmiInputs,
        _transforms.DeltaActions,
    ]
    # push() puts the inverse first: deltas are made absolute before the output trim.
    assert [type(t) for t in data_config.data_transforms.outputs] == [
        _transforms.AbsoluteActions,
        xtac_umi_policy.XtacUmiOutputs,
    ]
    assert data_config.previous_state_keys == ()
    assert data_config.xtac_umi_policy == "rebased"
    assert data_config.xtac_umi_action_representation is None
    assert data_config.xtac_umi_use_head_pose is False
    assert data_config.xtac_umi_action_horizon == model_config.action_horizon


def test_rebased_without_delta_actions(tmp_path, model_config):
    factory = _config.LeRobotXtacUmiRebasedDataConfig(repo_id="Xense/demo", use_delta_cartesian_actions=False)
    data_config = factory.create(tmp_path, model_config)

    assert not any(isinstance(t, _transforms.DeltaActions) for t in data_config.data_transforms.inputs)
    assert not any(isinstance(t, _transforms.AbsoluteActions) for t in data_config.data_transforms.outputs)
    assert data_config.xtac_umi_policy == "rebased"


def test_frame_relative_wires_the_anchor_pair(tmp_path, model_config):
    factory = _config.LeRobotXtacUmiFrameRelativeDataConfig(repo_id="Xense/demo")
    data_config = factory.create(tmp_path, model_config)

    assert [type(t) for t in data_config.data_transforms.inputs] == [
        xtac_umi_frame_relative_policy.XtacUmiStateActions,
        xtac_umi_policy.XtacUmiInputs,
        xtac_umi_frame_relative_policy.XtacUmiFrameRelativePoses,
    ]
    # The chain back to absolute poses runs before the trim to the policy's action dim.
    assert [type(t) for t in data_config.data_transforms.outputs] == [
        xtac_umi_frame_relative_policy.XtacUmiFrameAbsolutePoses,
        xtac_umi_policy.XtacUmiOutputs,
    ]
    # The anchor frame comes from the state parquet column, never from video.
    assert data_config.previous_state_keys == ("observation.state",)
    assert data_config.state_anchor == "episode_start"
    assert data_config.xtac_umi_policy == "frame_relative"
    assert data_config.xtac_umi_action_representation == "frame_relative"
    assert data_config.data_transforms.inputs[-1].action_representation == "frame_relative"
    assert data_config.data_transforms.outputs[0].action_representation == "frame_relative"
    assert data_config.xtac_umi_use_head_pose is False
    assert data_config.xtac_umi_action_horizon == model_config.action_horizon


def test_frame_relative_anchor_defaults_to_episode_start(tmp_path, model_config):
    factory = _config.LeRobotXtacUmiFrameRelativeDataConfig(repo_id="Xense/demo")
    assert factory.state_anchor == "episode_start"

    (frame_relative,) = [
        t
        for t in factory.create(tmp_path, model_config).data_transforms.inputs
        if isinstance(t, xtac_umi_frame_relative_policy.XtacUmiFrameRelativePoses)
    ]
    assert frame_relative.state_anchor == "episode_start"


def test_frame_relative_passes_previous_frame_anchor_through(tmp_path, model_config):
    factory = _config.LeRobotXtacUmiFrameRelativeDataConfig(repo_id="Xense/demo", state_anchor="previous_frame")
    data_config = factory.create(tmp_path, model_config)

    (frame_relative,) = [
        t
        for t in data_config.data_transforms.inputs
        if isinstance(t, xtac_umi_frame_relative_policy.XtacUmiFrameRelativePoses)
    ]
    assert frame_relative.state_anchor == "previous_frame"
    assert data_config.state_anchor == "previous_frame"


def test_frame_relative_rejects_an_unknown_anchor(tmp_path, model_config):
    """YAML does not enforce the Literal, so an unknown anchor must fail in create()."""
    factory = _config.LeRobotXtacUmiFrameRelativeDataConfig(repo_id="Xense/demo", state_anchor="first_frame")
    with pytest.raises(ValueError, match="state_anchor must be"):
        factory.create(tmp_path, model_config)


def test_frame_relative_rejects_an_unknown_action_representation(tmp_path, model_config):
    """YAML does not enforce the Literal, so an unknown representation must fail in create()."""
    factory = _config.LeRobotXtacUmiFrameRelativeDataConfig(repo_id="Xense/demo", action_representation="absolute")
    with pytest.raises(ValueError, match="action_representation must be"):
        factory.create(tmp_path, model_config)


def test_action_representation_round_trips_through_yaml():
    config = _yaml_loader.loads(
        """
data:
  type: LeRobotXtacUmiFrameRelativeDataConfig
  repo_id: Xense/demo
  action_representation: chunk_relative
""",
        name="chunk_xtac_umi",
    )
    assert config.data.action_representation == "chunk_relative"

    dumped = _yaml_loader.dump(config)
    assert "action_representation: chunk_relative" in dumped
    assert _yaml_loader.loads(dumped, name="chunk_xtac_umi") == config


@pytest.mark.parametrize(("use_head_pose", "action_dim"), [(False, 20), (True, 29)])
def test_frame_relative_output_dim_follows_the_head_pose(tmp_path, model_config, use_head_pose, action_dim):
    factory = _config.LeRobotXtacUmiFrameRelativeDataConfig(repo_id="Xense/demo", use_head_pose=use_head_pose)
    data_config = factory.create(tmp_path, model_config)

    (outputs,) = [t for t in data_config.data_transforms.outputs if isinstance(t, xtac_umi_policy.XtacUmiOutputs)]
    assert outputs.action_dim == action_dim
    assert data_config.xtac_umi_use_head_pose is use_head_pose


@pytest.mark.parametrize("factory_cls", _FACTORIES, ids=lambda cls: cls.__name__)
def test_head_view_wiring_is_shared(tmp_path, model_config, factory_cls):
    factory = factory_cls(
        repo_id="Xense/demo",
        use_head_camera=True,
        head_camera_key="observation.images.head_left",
        head_valid_key="observation.head_valid",
    )
    data_config = factory.create(tmp_path, model_config)

    (repack,) = data_config.repack_transforms.inputs
    assert repack.structure["images"] == {
        "left_wrist": "observation.images.left_wrist",
        "right_wrist": "observation.images.right_wrist",
        "head": "observation.images.head_left",
    }
    assert repack.structure["head_valid"] == "observation.head_valid"
    assert data_config.required_video_keys == ("observation.images.head_left",)
    assert data_config.required_scalar_keys == ("observation.head_valid",)
    assert data_config.xtac_umi_head_camera == _config.XtacUmiHeadCameraConfig(
        use_head_camera=True,
        head_camera_key="observation.images.head_left",
        head_valid_key="observation.head_valid",
    )


@pytest.mark.parametrize("factory_cls", _FACTORIES, ids=lambda cls: cls.__name__)
def test_head_valid_requires_head_camera(tmp_path, model_config, factory_cls):
    factory = factory_cls(repo_id="Xense/demo", head_valid_key="observation.head_valid")
    with pytest.raises(ValueError, match="head_valid_key requires use_head_camera=True"):
        factory.create(tmp_path, model_config)


@pytest.mark.parametrize("factory_cls", _FACTORIES, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("field", ["use_relative_pose_actions", "use_frame_relative_poses"])
def test_retired_action_mode_switches_are_gone(factory_cls, field):
    """The factory picks the action encoding; a leftover switch would re-open the mix-up."""
    assert field not in {f.name for f in dataclasses.fields(factory_cls)}
    with pytest.raises(TypeError):
        factory_cls(repo_id="Xense/demo", **{field: True})


def test_registry_exposes_new_names_and_rejects_the_retired_name():
    data_configs = _registry.all_registries()["DATA_CONFIGS"]
    assert data_configs["LeRobotXtacUmiRebasedDataConfig"] is _config.LeRobotXtacUmiRebasedDataConfig
    assert data_configs["LeRobotXtacUmiFrameRelativeDataConfig"] is _config.LeRobotXtacUmiFrameRelativeDataConfig

    # The retired name is not registered, and nothing resolves it to a new factory.
    assert "LeRobotXtacUmiDataConfig" not in data_configs
    with pytest.raises(KeyError, match="LeRobotXtacUmiDataConfig"):
        _registry.resolve(data_configs, "LeRobotXtacUmiDataConfig")
    with pytest.raises(KeyError):
        _registry.resolve(_registry.MODELS, "LeRobotXtacUmiDataConfig")

    known = _registry.all_known_classes()
    assert known[_config.LeRobotXtacUmiRebasedDataConfig] == "LeRobotXtacUmiRebasedDataConfig"
    assert known[_config.LeRobotXtacUmiFrameRelativeDataConfig] == "LeRobotXtacUmiFrameRelativeDataConfig"
    assert _registry.class_to_type_name(_config.LeRobotXtacUmiRebasedDataConfig) == "LeRobotXtacUmiRebasedDataConfig"


def test_retired_name_in_yaml_is_rejected():
    with pytest.raises(KeyError, match="LeRobotXtacUmiDataConfig"):
        _yaml_loader.loads(
            """
data:
  type: LeRobotXtacUmiDataConfig
  repo_id: Xense/demo
""",
            name="retired_xtac_umi",
        )


@pytest.mark.parametrize("factory_cls", _FACTORIES, ids=lambda cls: cls.__name__)
def test_new_names_load_and_dump_unchanged(factory_cls):
    type_name = factory_cls.__name__
    config = _yaml_loader.loads(
        f"""
data:
  type: {type_name}
  repo_id: Xense/demo
""",
        name="xtac_umi",
    )
    assert type(config.data) is factory_cls

    dumped = _yaml_loader.dump(config)
    assert f"type: {type_name}" in dumped
    assert _yaml_loader.loads(dumped, name="xtac_umi") == config


def test_retired_switch_in_yaml_is_rejected():
    with pytest.raises(TypeError):
        _yaml_loader.loads(
            """
data:
  type: LeRobotXtacUmiFrameRelativeDataConfig
  repo_id: Xense/demo
  use_relative_pose_actions: true
""",
            name="retired_switch",
        )


@pytest.mark.parametrize("name", _REBASED_EXAMPLES)
def test_rebased_examples_name_the_rebased_factory(name):
    config = _config.get_config(name)
    assert isinstance(config.data, _config.LeRobotXtacUmiRebasedDataConfig)


@pytest.mark.parametrize(("name", "horizon"), _FRAME_RELATIVE_EXAMPLES)
def test_frame_relative_examples_use_raw_hand_data(name, horizon):
    config = _config.get_config(name)
    assert isinstance(config.data, _config.LeRobotXtacUmiFrameRelativeDataConfig)
    assert config.data.repo_id == "Xense/xtac-umi-g1-pick-place-new-261211"
    assert config.data.state_anchor == "episode_start"
    assert config.data.use_head_pose is False
    assert config.data.use_head_camera is False
    assert config.model.action_horizon == horizon


@pytest.mark.parametrize(
    ("name", "repo_id", "use_head"),
    [
        ("pi05_base_xtac_umi_g1_pick_place_chunk_relative_1221_h100", "Xense/xtac-umi-g1-pick-place-new-261211", False),
        (
            "pi05_base_xtac_umi_g1_pick_place_chunk_relative_plus_real_1222_h100",
            "Xense/xtac-umi-g1-pick-place-new-261211-chunk-relative-plus-real-1119",
            False,
        ),
        (
            "pi05_base_xtac_umi_g1_pick_place_chunk_relative_plus_real_head_1222_h100",
            "Xense/xtac-umi-g1-pick-place-new-261211-chunk-relative-plus-real-1119-head",
            True,
        ),
    ],
)
def test_chunk_relative_examples_load_and_wire_both_transforms(tmp_path, name, repo_id, use_head):
    config = _config.get_config(name)
    assert isinstance(config.data, _config.LeRobotXtacUmiFrameRelativeDataConfig)
    assert config.data.repo_id == repo_id
    assert config.data.action_representation == "chunk_relative"
    assert config.data.state_anchor == "episode_start"
    assert config.model.action_horizon == 50
    assert config.data.use_head_pose is False
    assert config.data.use_head_camera is use_head

    data = config.data.create(tmp_path, config.model)
    assert data.previous_state_keys == ("observation.state",)
    assert data.required_video_keys == (("observation.images.head",) if use_head else ())
    assert data.required_scalar_keys == (("observation.head_valid",) if use_head else ())
    assert data.xtac_umi_action_horizon == 50
    assert data.xtac_umi_policy == "frame_relative"
    assert data.xtac_umi_action_representation == "chunk_relative"
    assert data.data_transforms.inputs[-1].action_representation == "chunk_relative"
    assert data.data_transforms.outputs[0].action_representation == "chunk_relative"
