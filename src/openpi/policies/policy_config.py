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

# Advertised in the policy metadata; clients refuse other values because the
# episode contract (no periodic reset, server-side episode enforcement) differs.
MEMORY_FORMAT = "sliding-v2"


def _has_top_level_key(params: Any, key: str) -> bool:
    keys = getattr(params, "keys", None)
    if keys is None:
        raise ValueError("Restored params must be a mapping to verify target_memory parameters")
    return key in keys()


def _validate_target_memory_params(params: Any, memory_history: int) -> None:
    """Refuse checkpoints whose target-memory weights disagree with the config.

    Loading such a checkpoint would either silently drop trained memory weights or
    serve uninitialized ones; both change what the policy does on the robot.
    """
    has_target_memory = _has_top_level_key(params, "target_memory")
    if has_target_memory and not memory_history:
        raise ValueError(
            "Checkpoint has target_memory parameters but the model config sets memory_history=0; "
            "refusing to silently drop trained memory weights"
        )
    if memory_history and not has_target_memory:
        raise ValueError(
            f"Model config sets memory_history={memory_history} but the checkpoint has no target_memory "
            "parameters; refusing to serve with uninitialized memory"
        )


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

    # Check if this is a PyTorch model by looking for model.safetensors
    weight_path = os.path.join(checkpoint_dir, "model.safetensors")
    is_pytorch = os.path.exists(weight_path)
    hist_horizon = getattr(train_config.model, "hist_horizon", 1)
    memory_history = getattr(train_config.model, "memory_history", 0)
    if is_pytorch and hist_horizon > 1:
        raise ValueError("Memory inference requires a JAX model")

    logging.info("Loading model...")
    if is_pytorch:
        model = train_config.model.load_pytorch(train_config, weight_path)
        model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    else:
        params = _model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16)
        _validate_target_memory_params(params, memory_history)
        model = train_config.model.load(params)
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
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

    metadata = dict(train_config.policy_metadata or {})
    metadata["memory"] = {
        "format": MEMORY_FORMAT,
        "hist_horizon": hist_horizon,
        "hist_interval": getattr(data_config, "hist_interval", 1),
        "memory_history": memory_history,
    }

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
        metadata=metadata,
        is_pytorch=is_pytorch,
        pytorch_device=pytorch_device if is_pytorch else None,
    )
