import dataclasses
from typing import TYPE_CHECKING, override

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from openpi.models import model as _model
import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

if TYPE_CHECKING:
    from openpi.models.pi0 import Pi0


@dataclasses.dataclass(frozen=True)
class Pi0Config(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = None  # type: ignore
    # Pi05 has two differences from Pi0:
    # - the state input is part of the discrete language tokens rather than a continuous input that is part of the suffix
    # - the action expert uses adaRMSNorm to inject the flow matching timestep
    pi05: bool = False
    # This config option is not used directly by the model, but it is read by the ModelTransformFactory.
    discrete_state_input: bool = None  # type: ignore
    # Encode all camera views in one larger SigLIP batch. This is equivalent to
    # one encoder call per view but avoids repeated launches and FSDP parameter use.
    batch_image_views: bool = False
    # training-time RTC config
    enable_training_time_rtc: bool = False
    max_delay: int = 10  # steps 330ms @ 30fps
    # Number of oldest-to-newest observation units in each training input.
    hist_horizon: int = 1
    # Additional head-camera observations for training the recurrent target memory.
    # Zero selects the sliding window alone, with no new parameters.
    memory_history: int = 0

    def __post_init__(self):
        if self.hist_horizon < 1 or self.memory_history < 0:
            raise ValueError("hist_horizon must be positive and memory_history non-negative.")
        if self.memory_history and (not self.pi05 or self.hist_horizon == 1):
            raise ValueError("Target memory requires pi05 with a multi-frame sliding window.")
        if self.hist_horizon > 1 and self.enable_training_time_rtc:
            raise ValueError("Temporal observation history is incompatible with training-time RTC.")
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)

    @property
    @override
    def model_type(self) -> _model.ModelType:
        if self.pi05:
            return _model.ModelType.PI05
        return _model.ModelType.PI0

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        from openpi.models.pi0 import Pi0

        return Pi0(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        history_shape = (self.hist_horizon,) if self.hist_horizon > 1 else ()
        image_spec = jax.ShapeDtypeStruct([batch_size, *history_shape, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)
        prompt_shape = [batch_size, *history_shape, self.max_token_len]
        memory_shape = [batch_size, self.memory_history]

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "left_wrist_0_rgb": image_spec,
                    "right_wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "left_wrist_0_rgb": image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct(prompt_shape, jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct(prompt_shape, bool),
                history_mask=jax.ShapeDtypeStruct([batch_size, *history_shape], bool) if history_shape else None,
                memory_images=(
                    jax.ShapeDtypeStruct([*memory_shape, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
                    if self.memory_history
                    else None
                ),
                memory_mask=jax.ShapeDtypeStruct(memory_shape, bool) if self.memory_history else None,
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """Returns the freeze filter based on the model config."""
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(
                gemma_params_filter,
            )
            if "lora" not in self.action_expert_variant:
                # If only freeze gemma params, exclude action expert params.
                filters.append(
                    nnx.Not(action_expert_params_filter),
                )
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(
                action_expert_params_filter,
            )
            has_lora = True

        if has_lora:
            # If any lora is used, exclude all lora params.
            filters.append(
                nnx.Not(nnx_utils.PathRegex(".*lora.*")),
            )
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)
