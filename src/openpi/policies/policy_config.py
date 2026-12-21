import json
import logging
import os
import pathlib
from typing import Any

import jax.numpy as jnp

import openpi.models.model as _model
import openpi.policies.policy as _policy
import openpi.shared.download as download
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config
import openpi.transforms as transforms


def _same_setting(recorded: Any, expected: Any) -> bool:
    # True == 1 in Python, so the types are compared as well: a checkpoint that recorded 1 for
    # a boolean setting must not pass as the boolean the serve config resolves to.
    return type(recorded) is type(expected) and recorded == expected


def _check_xtac_head_camera(checkpoint_dir: pathlib.Path, data_config: _config.DataConfig) -> None:
    sidecar = checkpoint_dir / "assets" / "xtac_umi_head_camera.json"
    try:
        contents = sidecar.read_text(encoding="utf-8")
    except FileNotFoundError:
        logging.warning(
            "Legacy XTac-UMI checkpoint %s has no recorded training use_head_camera setting.", checkpoint_dir
        )
        return

    try:
        recorded = json.loads(contents)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid XTac-UMI head camera metadata in {sidecar}: {error}") from error
    trained_use_head_camera = recorded.get("use_head_camera") if isinstance(recorded, dict) else None
    if not isinstance(trained_use_head_camera, bool):
        raise ValueError(f"Expected a boolean use_head_camera in {sidecar}")

    head_camera = data_config.xtac_umi_head_camera
    serve_use_head_camera = head_camera.use_head_camera if head_camera is not None else False
    if trained_use_head_camera != serve_use_head_camera:
        raise ValueError(
            f"XTac-UMI checkpoint {checkpoint_dir} was trained with use_head_camera={trained_use_head_camera}, "
            f"but the serve YAML specifies use_head_camera={serve_use_head_camera}."
        )


def _check_xtac_umi_policy_asset(checkpoint_dir: pathlib.Path, expected: dict[str, Any]) -> None:
    sidecar = checkpoint_dir / "assets" / _checkpoints.XTAC_UMI_POLICY_ASSET
    try:
        contents = sidecar.read_text(encoding="utf-8")
    except FileNotFoundError:
        if expected.get("action_representation") == "chunk_relative":
            # Nothing records how a legacy checkpoint encodes its actions, so loading one as
            # chunk-relative would decode chained actions chunk-wise instead of refusing.
            raise ValueError(
                f"XTac-UMI checkpoint {checkpoint_dir} has no recorded xtac_umi_policy settings, so it "
                "cannot be served as a chunk-relative policy (action_representation='chunk_relative')."
            ) from None
        logging.warning("Legacy XTac-UMI checkpoint %s has no recorded xtac_umi_policy settings.", checkpoint_dir)
        return

    try:
        recorded = json.loads(contents)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid XTac-UMI policy metadata in {sidecar}: {error}") from error
    if not isinstance(recorded, dict):
        raise ValueError(f"Expected a JSON object in {sidecar}")

    for key, value in expected.items():
        if key not in recorded:
            raise ValueError(f"Missing {key} in {sidecar}")
        if not _same_setting(recorded[key], value):
            raise ValueError(
                f"XTac-UMI checkpoint {checkpoint_dir} was trained with {key}={recorded[key]!r}, "
                f"but the serve config resolves to {key}={value!r}."
            )
    unexpected = sorted(set(recorded) - set(expected))
    if unexpected:
        raise ValueError(f"Unexpected keys {unexpected} in {sidecar}")


def _check_xtac_umi_policy(
    checkpoint_dir: pathlib.Path, train_config: _config.TrainConfig, data_config: _config.DataConfig
) -> None:
    """Fail before any weights are read when the checkpoint was trained with other XTac-UMI settings."""
    expected = _checkpoints.xtac_umi_policy_description(data_config)
    if expected is None:
        return

    # create() copies the horizon from the model config; a mismatch would advertise a chunk
    # length the model never produces.
    model_horizon = train_config.model.action_horizon
    if data_config.xtac_umi_action_horizon != model_horizon:
        raise ValueError(
            f"XTac-UMI data config resolves to action_horizon={data_config.xtac_umi_action_horizon}, "
            f"but the model produces {model_horizon}-step chunks."
        )

    _check_xtac_umi_policy_asset(checkpoint_dir, expected)
    _check_xtac_head_camera(checkpoint_dir, data_config)


def _policy_metadata(train_config: _config.TrainConfig, data_config: _config.DataConfig) -> dict[str, Any] | None:
    description = _checkpoints.xtac_umi_policy_description(data_config)
    if description is None:
        return train_config.policy_metadata
    metadata = {**(train_config.policy_metadata or {}), **description}
    # Guards training/deployment agreement only; clients do not read it.
    metadata.pop("use_delta_actions", None)
    if description["xtac_umi_policy"] != "frame_relative":
        # A rebased policy has no anchor: drop a stale key the serve YAML may still carry, so the
        # metadata never advertises one next to a single-frame policy.
        metadata.pop("state_anchor", None)
    if "action_representation" not in description:
        # Same for the action representation: only a chunk-relative policy advertises one, so a
        # stale key in the serve YAML must not reach a frame-relative or rebased client.
        metadata.pop("action_representation", None)
    return metadata


def create_trained_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    pytorch_device: str | None = None,
) -> _policy.Policy:
    """Create a policy from a trained checkpoint.

    Args:
        train_config: The training config to use to create the model.
        checkpoint_dir: The directory to load the model from.
        repack_transforms: Optional transforms that will be applied before any other transforms.
        sample_kwargs: The kwargs to pass to the `sample_actions` method. If not provided, the default
            kwargs will be used.
        default_prompt: The default prompt to use for the policy. Will inject the prompt into the input
            data if it doesn't already exist.
        norm_stats: The norm stats to use for the policy. If not provided, the norm stats will be loaded
            from the checkpoint directory.
        pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda", "cuda:0").
                      If None and is_pytorch=True, will use "cuda" if available, otherwise "cpu".

    Note:
        The function automatically detects whether the model is PyTorch-based by checking for the
        presence of "model.safensors" in the checkpoint directory.
    """
    repack_transforms = repack_transforms or transforms.Group()
    checkpoint_dir = download.maybe_download(str(checkpoint_dir))
    # The data config is what the policy will actually run with, so it is built before the model
    # is loaded: a checkpoint trained with other XTac-UMI settings must fail before any weights
    # are read. It is created exactly once and reused for the transforms and the metadata below.
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    _check_xtac_umi_policy(checkpoint_dir, train_config, data_config)

    # Check if this is a PyTorch model by looking for model.safetensors
    weight_path = os.path.join(checkpoint_dir, "model.safetensors")
    is_pytorch = os.path.exists(weight_path)

    logging.info("Loading model...")
    if is_pytorch:
        model = train_config.model.load_pytorch(train_config, weight_path)
        model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    else:
        model = train_config.model.load(_model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16))
    if norm_stats is None:
        # We are loading the norm stats from the checkpoint instead of the config assets dir to make sure
        # that the policy is using the same normalization stats as the original training process.
        if data_config.asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", data_config.asset_id)

    # Determine the device to use for PyTorch models
    if is_pytorch and pytorch_device is None:
        try:
            import torch

            pytorch_device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            pytorch_device = "cpu"

    return _policy.Policy(
        model,
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        sample_kwargs=sample_kwargs,
        metadata=_policy_metadata(train_config, data_config),
        is_pytorch=is_pytorch,
        pytorch_device=pytorch_device if is_pytorch else None,
    )
