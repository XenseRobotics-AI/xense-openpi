from __future__ import annotations

import asyncio
import concurrent.futures as futures
import dataclasses
import json
import logging
from typing import Any, Protocol

from etils import epath
import jax
import orbax.checkpoint as ocp
import orbax.checkpoint.future as future

from openpi.shared import array_typing as at
import openpi.shared.normalize as _normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.utils as training_utils
import openpi.transforms as _transforms

# Action space advertised by every XTac-UMI policy; clients refuse to run a checkpoint without it.
XTAC_UMI_ACTION_SPACE = "xtac_umi"
# Checkpoint asset holding the effective XTac-UMI policy settings recorded during training.
XTAC_UMI_POLICY_ASSET = "xtac_umi_policy.json"


def _xtac_umi_head_camera_json(data_config: _config.DataConfig) -> str | None:
    if data_config.xtac_umi_head_camera is None:
        return None
    return json.dumps(dataclasses.asdict(data_config.xtac_umi_head_camera))


def xtac_umi_policy_description(data_config: _config.DataConfig) -> dict[str, Any] | None:
    """Effective XTac-UMI policy settings of a created data config.

    This is the single description shared by the checkpoint asset written during training
    and the metadata served with the policy, so the two sides cannot drift apart. Returns
    None for data configs outside XTac-UMI.
    """
    policy = data_config.xtac_umi_policy
    if policy is None:
        return None

    head_camera = data_config.xtac_umi_head_camera
    description: dict[str, Any] = {
        "action_space": XTAC_UMI_ACTION_SPACE,
        "xtac_umi_policy": policy,
        "action_horizon": data_config.xtac_umi_action_horizon,
        "use_head_pose": data_config.xtac_umi_use_head_pose,
        "xtac_umi_use_head_camera": head_camera.use_head_camera if head_camera is not None else False,
    }
    representation = data_config.xtac_umi_action_representation
    if representation is not None and representation not in ("frame_relative", "chunk_relative"):
        # The factories validate this, but a hand-built DataConfig reaches here too: an
        # unknown value must never be recorded as if it were the chained default.
        raise ValueError(
            f"xtac_umi_action_representation must be 'frame_relative' or 'chunk_relative'; got {representation!r}."
        )

    if policy == "frame_relative":
        # Only frame-relative policies anchor their state. A rebased config keeps the DataConfig
        # default anchor, which means nothing to a single-frame policy: recording it would make
        # clients warn about an anchor they never send (examples/xtac_umi_bi_flexiv_rizon4_rt/main.py).
        description["state_anchor"] = data_config.state_anchor
        if representation == "chunk_relative":
            # Keep the original sidecar schema for chained actions. Serving checks the exact key set.
            description["action_representation"] = representation
    else:
        if representation is not None:
            raise ValueError(
                f"XTac-UMI policy {policy!r} has no frame-relative action representation; "
                f"got action_representation={representation!r}."
            )
        # Rebased policies delta-encode the TCP dims against the current state, unless the factory
        # was told not to; a client that integrates the chunk back has to be served the encoding the
        # checkpoint was trained with. Only the rebased policy uses DeltaActions.
        description["use_delta_actions"] = any(
            isinstance(transform, _transforms.DeltaActions) for transform in data_config.data_transforms.inputs
        )
    return description


def initialize_checkpoint_dir(
    checkpoint_dir: epath.Path | str, *, keep_period: int | None, overwrite: bool, resume: bool
) -> tuple[ocp.CheckpointManager, bool]:
    checkpoint_dir = epath.Path(checkpoint_dir).resolve()
    resuming = False
    if checkpoint_dir.exists():
        if overwrite:
            checkpoint_dir.rmtree()
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            logging.info(f"Wiped checkpoint directory {checkpoint_dir}")
        elif resume:
            resuming = True
        else:
            raise FileExistsError(
                f"Checkpoint directory {checkpoint_dir} already exists. Use --overwrite or --resume "
                "to indicate how to handle it."
            )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    mngr = ocp.CheckpointManager(
        checkpoint_dir,
        item_handlers={
            "assets": CallbackHandler(),
            "train_state": ocp.PyTreeCheckpointHandler(),
            "params": ocp.PyTreeCheckpointHandler(),
        },
        options=ocp.CheckpointManagerOptions(
            max_to_keep=1,
            keep_period=keep_period,
            create=False,
            async_options=ocp.AsyncOptions(timeout_secs=7200),
        ),
    )

    # Special case: the checkpoint directory exists and the user requests to resume training, but the training run did
    # not get to the first checkpoint saved. In this case, we don't actually want the train script to try and restore a
    # checkpoint, since it will fail.
    if resuming and tuple(mngr.all_steps()) in [(), (0,)]:
        logging.info("Checkpoint directory exists, but does not contain any checkpoints. Aborting resume.")
        resuming = False

    return mngr, resuming


def save_state(
    checkpoint_manager: ocp.CheckpointManager,
    state: training_utils.TrainState,
    data_loader: _data_loader.DataLoader,
    step: int,
):
    def save_assets(directory: epath.Path):
        # Save the normalization stats.
        data_config = data_loader.data_config()
        norm_stats = data_config.norm_stats
        if norm_stats is not None and data_config.asset_id is not None:
            _normalize.save(directory / data_config.asset_id, norm_stats)

        head_camera_json = _xtac_umi_head_camera_json(data_config)
        if head_camera_json is not None:
            (directory / "xtac_umi_head_camera.json").write_text(head_camera_json + "\n", encoding="utf-8")

        description = xtac_umi_policy_description(data_config)
        if description is not None:
            (directory / XTAC_UMI_POLICY_ASSET).write_text(json.dumps(description) + "\n", encoding="utf-8")

    # Split params that can be used for inference into a separate item.
    with at.disable_typechecking():
        train_state, params = _split_params(state)
    items = {
        "assets": save_assets,
        "train_state": train_state,
        "params": {"params": params},
    }
    checkpoint_manager.save(step, items)


def restore_state(
    checkpoint_manager: ocp.CheckpointManager,
    state: training_utils.TrainState,
    data_loader: _data_loader.DataLoader,
    step: int | None = None,
) -> training_utils.TrainState:
    del data_loader

    with at.disable_typechecking():
        # Split params that can be used for inference into a separate item.
        train_state, params = _split_params(state)
        restored = checkpoint_manager.restore(
            step,
            items={
                "train_state": train_state,
                "params": {"params": params},
            },
        )
    return _merge_params(restored["train_state"], restored["params"])


def load_norm_stats(assets_dir: epath.Path | str, asset_id: str) -> dict[str, _normalize.NormStats] | None:
    norm_stats_dir = epath.Path(assets_dir) / asset_id
    norm_stats = _normalize.load(norm_stats_dir)
    logging.info(f"Loaded norm stats from {norm_stats_dir}")
    return norm_stats


class Callback(Protocol):
    def __call__(self, directory: epath.Path) -> None: ...


class CallbackHandler(ocp.AsyncCheckpointHandler):
    """A CheckpointHandler for calling an arbitrary function asynchronously. Only for saving, not for restoring."""

    def save(self, directory: epath.Path, args: CallbackSave):
        if jax.process_index() == 0:
            args.callback(directory)

    async def async_save(self, directory: epath.Path, args: CallbackSave) -> list[futures.Future]:
        return [future.CommitFutureAwaitingContractedSignals(asyncio.to_thread(self.save, directory, args))]

    def restore(self, *args, **kwargs):
        raise NotImplementedError("CallbackHandler does not support restore")


@ocp.args.register_with_handler(CallbackHandler, for_save=True)
@dataclasses.dataclass
class CallbackSave(ocp.args.CheckpointArgs):
    callback: Callback


@ocp.args.register_with_handler(CallbackHandler, for_restore=True)
class CallbackRestore(ocp.args.CheckpointArgs): ...


def _split_params(state: training_utils.TrainState) -> tuple[training_utils.TrainState, at.Params]:
    if state.ema_params is not None:
        params = state.ema_params
        train_state = dataclasses.replace(state, ema_params=None)
    else:
        params = state.params
        train_state = dataclasses.replace(state, params={})
    return train_state, params


def _merge_params(train_state: training_utils.TrainState, params: dict[str, at.Params]) -> training_utils.TrainState:
    # Revert the logic inside `_split_params`. Assumes that existence of `params` means that EMA params were used during the split.
    if train_state.params:
        return dataclasses.replace(train_state, ema_params=params["params"])
    return dataclasses.replace(train_state, params=params["params"])
